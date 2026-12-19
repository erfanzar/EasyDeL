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

"""Plug-and-play Prime Intellect Environments Hub (``verifiers`` v0/v1) integration for EasyDeL."""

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

from ._base import AgenticEnvironment, ResetResult, StepResult, register_environment
from .harnesses import HarnessTITOGateway, SubagentTrainingMode

if tp.TYPE_CHECKING:
    from easydel.trainers._online_rl.trajectory import OnlineRLTrajectory

    from .synthetic import DifficultyTracker

logger = get_logger(__name__)

PrimeRolloutMode = tp.Literal["auto", "gateway", "step"]

# Held-out evaluation benchmarks blocked from silent RL training splits.
DEFAULT_BLOCKED_EVAL_ENVS: frozenset[str] = frozenset(
    (
        "aime aime24 aime25 aime2024 aime2025 aime-2024 aime-2025 "
        "deep-swe deep-swe-1-1 deepswe gameasg gamedevbench "
        "gpqa gpqa-diamond gpqa_diamond hle humanitys-last-exam humanitys_last_exam "
        "livecodebench livecodebench-v5 livecodebench-v6 math-500 math500 mmlu-pro mmlu_pro "
        "supergpqa super-gpqa swe-bench-pro swebench-pro swe-bench-verified swebench-verified "
        "terminal-bench terminal-bench-2 terminal-bench-2-1 terminal-bench-2.1 terminal-bench-pro"
    ).split()
)

_ENV_CACHE_LOCK = threading.Lock()
_ENV_CACHE: dict[str, tp.Any] = {}
_INSTALL_LOCKS_GUARD = threading.Lock()
_INSTALL_LOCKS: dict[str, threading.Lock] = {}
_BG_LOOP_LOCK = threading.Lock()
_BG_LOOP: asyncio.AbstractEventLoop | None = None
_BG_LOOP_THREAD: threading.Thread | None = None
_V1_SERVING_STATE: dict[int, dict[str, tp.Any]] = {}
_PRIME_SHORTHAND_PREFIXES = ("prime_hub:", "prime-hub:", "prime:", "verifiers:")
_V1_ENV_TOP_KEYS = frozenset(
    "id taskset agent solver judge retries timeout interception max_concurrent_agents runtime harness".split()
)
_MISSING_ENV_NEEDLES = (
    "no module named",
    "not installed",
    "not found",
    "could not find environment",
    "failed to import",
    "prime env install",
    "vf-install",
)


def _run_async(coro: collections.abc.Coroutine[tp.Any, tp.Any, tp.Any], timeout: float | None = None) -> tp.Any:
    """Execute ``coro`` safely on a shared background asyncio event loop thread."""
    global _BG_LOOP, _BG_LOOP_THREAD
    with _BG_LOOP_LOCK:
        if _BG_LOOP is None or _BG_LOOP.is_closed() or _BG_LOOP_THREAD is None or not _BG_LOOP_THREAD.is_alive():
            loop = asyncio.new_event_loop()

            def _loop_runner() -> None:
                asyncio.set_event_loop(loop)
                loop.run_forever()

            thread = threading.Thread(target=_loop_runner, name="ed-prime-hub-async", daemon=True)
            thread.start()
            _BG_LOOP, _BG_LOOP_THREAD = loop, thread
        active_loop = _BG_LOOP
    return asyncio.run_coroutine_threadsafe(coro, active_loop).result(timeout=timeout)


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
    return re.sub(r"[\s_]+", "-", slug.rsplit("/", 1)[-1].strip().lower())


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
    blocked_norm = {str(item).strip().lower().replace("_", "-") for item in blocked_names}
    if slug.strip().lower().replace("_", "-") in blocked_norm or _slug_basename(slug) in blocked_norm:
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


def install_prime_environment(slug: str, *, version: str | None = None, timeout: float = 300.0) -> None:
    """Install a Prime Intellect Environments Hub package via ``prime env install`` or ``vf-install``."""
    norm_slug, norm_ver = _normalize_slug_and_version(slug, version)
    install_target = f"{norm_slug}@{norm_ver}" if norm_ver else norm_slug
    with _INSTALL_LOCKS_GUARD:
        lock = _INSTALL_LOCKS.setdefault(install_target, threading.Lock())
    with lock:
        if prime_bin := shutil.which("prime"):
            cmd = [prime_bin, "env", "install", install_target]
        elif vf_bin := shutil.which("vf-install"):
            cmd = [vf_bin, install_target]
        else:
            raise RuntimeError(
                f"Prime Hub environment {install_target!r} is not installed locally and neither "
                "`prime` nor `vf-install` CLI was found on PATH. Install the Prime CLI with "
                f"`uv tool install prime` and run `prime env install {install_target}`."
            )
        logger.info("Auto-installing Prime Intellect Hub environment %s via %s", install_target, " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout), check=False)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
            raise RuntimeError(
                f"Failed to install Prime Hub environment {install_target!r} (rc={proc.returncode}): {tail}"
            )
        importlib.invalidate_caches()


def clear_prime_environment_cache() -> None:
    """Clear the process-local cache of loaded Prime Intellect ``verifiers`` environment instances."""
    with _ENV_CACHE_LOCK:
        _ENV_CACHE.clear()


def _is_missing_env_error(exc: Exception) -> bool:
    return isinstance(exc, (ImportError, ModuleNotFoundError, FileNotFoundError)) or any(
        n in str(exc).lower() for n in _MISSING_ENV_NEEDLES
    )


def _call_verifiers_v1_load_environment(slug: str, env_args: collections.abc.Mapping[str, tp.Any]) -> tp.Any:
    loaders = importlib.import_module("verifiers.v1.utils.loaders")
    raw_args = dict(env_args)
    if isinstance(raw_args.get("taskset"), collections.abc.Mapping):
        cfg_dict = {**raw_args, "taskset": {"id": slug, **raw_args["taskset"]}}
    else:
        env_overrides = {k: v for k, v in raw_args.items() if k in _V1_ENV_TOP_KEYS}
        ts_kwargs = {k: v for k, v in raw_args.items() if k not in _V1_ENV_TOP_KEYS}
        runtime_ovr, harness_ovr = env_overrides.pop("runtime", None), env_overrides.pop("harness", None)
        cfg_dict = {**env_overrides, "taskset": {"id": slug, **ts_kwargs}}
        if runtime_ovr is not None or harness_ovr is not None:
            agent_cfg = dict(cfg_dict.get("agent") or {})
            if runtime_ovr is not None:
                agent_cfg["runtime"] = {"type": runtime_ovr} if isinstance(runtime_ovr, str) else runtime_ovr
            if harness_ovr is not None:
                agent_cfg["harness"] = {"id": harness_ovr} if isinstance(harness_ovr, str) else harness_ovr
            cfg_dict["agent"] = agent_cfg
    return loaders.load_environment(loaders.resolve_env_config(cfg_dict))


def _call_verifiers_load_environment(
    vf_mod: tp.Any, slug: str, env_args: collections.abc.Mapping[str, tp.Any]
) -> tp.Any:
    load_fn = getattr(vf_mod, "load_environment", None)
    if not callable(load_fn):
        try:
            importlib.import_module("verifiers.v1.utils.loaders")
        except ImportError as exc:
            raise AttributeError(
                "Installed `verifiers` module exposes neither `verifiers.load_environment` (v0) "
                "nor `verifiers.v1.utils.loaders.load_environment` (v1)."
            ) from exc
        return _call_verifiers_v1_load_environment(slug, env_args)

    tail = slug.rsplit("/", 1)[-1]
    candidates = list(dict.fromkeys(c for c in (slug, tail, tail.replace("-", "_")) if c))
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
    """Load (and optionally auto-install) a Prime Intellect ``verifiers`` environment by Hub slug."""
    norm_slug, norm_ver = _normalize_slug_and_version(slug, version)
    norm_args = dict(env_args) if env_args else {}
    if env_loader is not None:
        return env_loader(norm_slug, **norm_args)
    cache_key = f"{norm_slug}@{norm_ver or ''}:{_canonical_json(norm_args)}"
    if use_cache:
        with _ENV_CACHE_LOCK:
            if (cached := _ENV_CACHE.get(cache_key)) is not None:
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
    """Typed, JSON-serializable specification for one Prime Intellect Environments Hub entry."""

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
        weight_f = float(self.weight)
        if not math.isfinite(weight_f) or weight_f <= 0.0:
            raise ValueError(f"`weight` must be a finite positive float; got {self.weight!r}.")
        norm_split = str(self.split).strip().lower()
        if norm_split not in {"train", "eval", "test", "validation"}:
            raise ValueError(f"`split` must be 'train', 'eval', 'test', or 'validation'; got {self.split!r}.")
        if self.max_examples is not None and int(self.max_examples) <= 0:
            raise ValueError(f"`max_examples` must be positive when set; got {self.max_examples!r}.")
        if self.max_turns is not None and int(self.max_turns) <= 0:
            raise ValueError(f"`max_turns` must be positive when set; got {self.max_turns!r}.")
        mode = str(self.rollout_mode).strip().lower()
        if mode not in {"auto", "gateway", "step"}:
            raise ValueError(f"`rollout_mode` must be 'auto', 'gateway', or 'step'; got {self.rollout_mode!r}.")
        for attr, val in (
            ("name", norm_name),
            ("version", norm_ver),
            ("weight", weight_f),
            ("split", norm_split),
            ("rollout_mode", mode),
            ("env_args", dict(self.env_args) if self.env_args else {}),
            ("sampling_args", dict(self.sampling_args) if self.sampling_args else {}),
        ):
            object.__setattr__(self, attr, val)

    @property
    def full_name(self) -> str:
        return f"{self.name}@{self.version}" if self.version else self.name

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize into a plain JSON/YAML-compatible dictionary."""
        out: dict[str, tp.Any] = {
            "name": self.name,
            "weight": float(self.weight),
            "split": self.split,
            "rollout_mode": self.rollout_mode,
        }
        for k, v in (
            ("version", self.version),
            ("env_args", dict(self.env_args) if self.env_args else None),
            ("max_examples", int(self.max_examples) if self.max_examples is not None else None),
            ("max_turns", int(self.max_turns) if self.max_turns is not None else None),
            ("sampling_args", dict(self.sampling_args) if self.sampling_args else None),
        ):
            if v is not None:
                out[k] = v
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
        defaults = {"split": default_split, "rollout_mode": default_rollout_mode, "max_turns": default_max_turns}
        if isinstance(raw, str):
            return cls(name=raw, **defaults)
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str):
            return cls(name=raw[0], weight=float(raw[1]), **defaults)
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
            f"Unsupported Prime Hub environment spec {type(raw).__name__}; expected str, (str, weight), Mapping, or PrimeHubEnvSpec."
        )


def parse_prime_hub_shorthand(spec: str) -> list[PrimeHubEnvSpec] | None:
    """Parse ``'prime_hub:owner/env1,owner/env2@0.1.0'`` into a list of :class:`PrimeHubEnvSpec`."""
    stripped = str(spec).strip()
    lower = stripped.lower()
    for prefix in _PRIME_SHORTHAND_PREFIXES:
        if lower.startswith(prefix):
            body = stripped[len(prefix) :].strip()
            if not body:
                raise ValueError(f"Empty Prime Hub shorthand specification {spec!r}.")
            return [PrimeHubEnvSpec.from_any(p.strip()) for p in body.split(",") if p.strip()]
    return None


def is_prime_hub_spec(spec: tp.Any) -> bool:
    """Return ``True`` if ``spec`` denotes a Prime Intellect Environments Hub source or config."""
    if isinstance(spec, (PrimeHubEnvironments, PrimeHubEnvSpec)):
        return True
    if isinstance(spec, str):
        low = spec.strip().lower()
        return low in {"prime_hub", "prime_verifiers", "verifiers"} or any(
            low.startswith(p) for p in _PRIME_SHORTHAND_PREFIXES
        )
    if isinstance(spec, collections.abc.Mapping):
        kind = str(spec.get("type") or spec.get("name") or spec.get("environment") or "").strip().lower()
        return (
            kind in {"prime_hub", "prime_verifiers", "verifiers"}
            or "prime_hub_envs" in spec
            or ("envs" in spec and kind in {"", "prime_hub", "prime_verifiers", "verifiers"})
        )
    return False


# ---------------------------------------------------------------------------
# Lightweight stdlib AsyncOpenAI fallback client & verifiers v0/v1 helpers
# ---------------------------------------------------------------------------


def _ns_from_json(value: tp.Any) -> tp.Any:
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: _ns_from_json(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_ns_from_json(item) for item in value]
    return value


class _GatewayAsyncOpenAIClient:
    """Zero-dependency async OpenAI-compatible fallback client for :class:`HarnessTITOGateway`."""

    def __init__(self, *, base_url: str, api_key: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.chat = types.SimpleNamespace(completions=self)

    def _post_chat_sync(self, payload: dict[str, tp.Any]) -> tp.Any:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return _ns_from_json(json.loads(resp.read().decode("utf-8")))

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
        async_cls = getattr(importlib.import_module("openai"), "AsyncOpenAI", None)
        if async_cls is not None:
            return async_cls(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    except Exception:
        pass
    return _GatewayAsyncOpenAIClient(base_url=base_url, api_key=api_key, timeout=timeout)


def _extract_vf_dataset(
    vf_env: tp.Any, split: str = "train", max_examples: int | None = None
) -> list[dict[str, tp.Any]]:
    """Extract normalized task dictionaries from a ``verifiers`` environment (v0 or v1)."""
    want_eval = str(split).strip().lower() in {"eval", "test", "validation"}
    raw_ds: tp.Any = None
    for getter_name in ("get_eval_dataset", "get_dataset") if want_eval else ("get_dataset", "get_eval_dataset"):
        if callable(getter := getattr(vf_env, getter_name, None)):
            try:
                params = inspect.signature(getter).parameters
                kw = {}
                if max_examples is not None:
                    for key in ("n", "num_examples"):
                        if key in params:
                            kw[key] = int(max_examples)
                            break
                raw_ds = getter(**kw)
            except TypeError:
                raw_ds = getter()
            if raw_ds is not None:
                break
    if raw_ds is None:
        for attr in ("eval_dataset", "dataset", "taskset") if want_eval else ("dataset", "taskset", "eval_dataset"):
            if (cand := getattr(vf_env, attr, None)) is not None:
                raw_ds = cand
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
        elif hasattr(item, "data") and callable(getattr(item.data, "model_dump", None)):
            dumped = dict(item.data.model_dump())
            if getattr(item, "key", None) and "task_id" not in dumped:
                dumped["task_id"] = str(item.key)
            dumped["_vf_v1_task"] = item
            rows.append(dumped)
        elif dataclasses.is_dataclass(item):
            rows.append(dataclasses.asdict(item))
        elif callable(getattr(item, "model_dump", None)):
            rows.append(dict(item.model_dump()))
        else:
            rows.append({"prompt": str(item)})
    return rows


def _normalize_prompt_messages(prompt: tp.Any, system_prompt: str | None = None) -> list[dict[str, tp.Any]]:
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


def _coerce_completion_messages(raw_comp: tp.Any) -> list[dict[str, tp.Any]]:
    if isinstance(raw_comp, list):
        return [
            dict(m) if isinstance(m, collections.abc.Mapping) else {"role": "assistant", "content": str(m)}
            for m in raw_comp
        ]
    if isinstance(raw_comp, str):
        return [{"role": "assistant", "content": raw_comp}]
    return []


def _format_env_response_messages(resp: tp.Any) -> tuple[list[dict[str, tp.Any]], str]:
    if resp is None:
        return [], ""
    if isinstance(resp, str):
        return [{"role": "user", "content": resp}], resp
    if isinstance(resp, collections.abc.Mapping):
        msg = {"role": "user", **resp}
        return [msg], str(msg.get("content", ""))
    if isinstance(resp, (list, tuple)):
        msgs, texts = [], []
        for item in resp:
            if isinstance(item, collections.abc.Mapping):
                m = {"role": "user", **item}
                msgs.append(m)
                if c := str(m.get("content", "")).strip():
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
    metrics: dict[str, tp.Any] = {}
    reward_val: tp.Any = None
    if isinstance(score_obj, (int, float)) and not isinstance(score_obj, bool):
        reward_val = float(score_obj)
    elif isinstance(score_obj, collections.abc.Mapping):
        reward_val = score_obj.get("reward") if score_obj.get("reward") is not None else score_obj.get("score")
        if isinstance(score_obj.get("metrics"), collections.abc.Mapping):
            metrics.update(score_obj["metrics"])
    elif score_obj is not None:
        reward_val = next(
            (getattr(score_obj, a) for a in ("reward", "score") if getattr(score_obj, a, None) is not None), None
        )
        if isinstance(getattr(score_obj, "metrics", None), collections.abc.Mapping):
            metrics.update(score_obj.metrics)

    if reward_val is None and isinstance(state, collections.abc.Mapping):
        if state.get("reward") is not None:
            reward_val = state["reward"]
        if isinstance(state.get("metrics"), collections.abc.Mapping):
            metrics.update(state["metrics"])
    if reward_val is None:
        return 0.0, metrics
    val = float(reward_val)
    return (val if math.isfinite(val) else 0.0), metrics


async def _maybe_await(result: tp.Any) -> tp.Any:
    return (await result) if inspect.isawaitable(result) else result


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
    rubric = getattr(vf_env, "rubric", None)
    score_fn = (getattr(rubric, "score_rollout", None) or getattr(rubric, "score", None)) if rubric is not None else None
    if not callable(score_fn):
        return _extract_reward_and_metrics(None, state)

    all_cands = {
        "prompt": prompt,
        "completion": completion,
        "answer": answer,
        "state": state,
        "task": task,
        "info": info,
    }
    for k in ("prompt", "completion", "answer", "task", "info"):
        state.setdefault(k, all_cands[k])
    params = inspect.signature(score_fn).parameters
    if len(params) == 1 and "state" in params:
        raw = await _maybe_await(score_fn(state))
    else:
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kw = dict(all_cands) if has_var_kw else {k: v for k, v in all_cands.items() if k in params}
        raw = await _maybe_await(score_fn(**call_kw))
    return _extract_reward_and_metrics(raw, state)


@contextlib.asynccontextmanager
async def _shared_v1_serving(vf_env: tp.Any):
    """Refcounted async context around ``verifiers.v1.Env.serving()`` safe for concurrent episodes."""
    key = id(vf_env)
    entry = _V1_SERVING_STATE.setdefault(key, {"lock": asyncio.Lock(), "count": 0, "cm": None})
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
    v1_clients = importlib.import_module("verifiers.v1.clients")
    v1_client_cfg = importlib.import_module("verifiers.v1.configs.client")
    v1_sampling = importlib.import_module("verifiers.v1.configs.sampling")

    client_cfg = v1_client_cfg.EvalClientConfig(
        base_url=base_url, api_key_var="EASYDEL_PRIME_GATEWAY_UNUSED_ENV", headers={"Authorization": f"Bearer {api_key}"}
    )
    sampling_obj = v1_sampling.Sampling(**sampling_args) if sampling_args else v1_sampling.Sampling()
    ctx = v1_clients.ModelContext(model=model_name, client=client_cfg, sampling=sampling_obj)
    try:
        async with _shared_v1_serving(vf_env):
            episode = await vf_env.run_episode(vf_task, ctx)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        return 0.0, {"prime_error": msg}, msg

    ep_errors = list(getattr(episode, "errors", ()) or ())
    if not bool(getattr(episode, "ok", True)) and ep_errors:
        last = ep_errors[-1]
        err_msg = f"{getattr(last, 'type', 'Error')}: {getattr(last, 'message', last)}"
        return 0.0, {"prime_error": err_msg}, err_msg
    traces = list(getattr(episode, "traces", ()) or ())
    if not traces:
        return 0.0, {"prime_error": "verifiers.v1 episode produced no traces"}, "verifiers.v1 episode produced no traces"

    trainable = [t for t in traces if getattr(t, "trainable", True)]
    target = trainable[-1] if trainable else traces[-1]
    reward = float(getattr(target, "reward", 0.0) or 0.0)
    raw_metrics = getattr(target, "metrics", None)
    metrics = (
        {str(k): getattr(v, "value", v) for k, v in raw_metrics.items()}
        if isinstance(raw_metrics, collections.abc.Mapping)
        else {}
    )
    return (
        reward if math.isfinite(reward) else 0.0,
        {
            "prime_metrics": metrics,
            "truncated": bool(getattr(episode, "is_timeout", False) or getattr(target, "is_timeout", False)),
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
    rollout_fn = getattr(vf_env, "rollout", None)
    if not callable(rollout_fn):
        return 0.0, {}, f"verifiers environment {type(vf_env).__name__} has no callable rollout()."

    rollout_input = {"prompt": prompt, "answer": answer, "info": dict(info), "task": task_name}
    params = inspect.signature(rollout_fn).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, tp.Any] = (
        {"input": rollout_input}
        if "input" in params
        else {k: v for k, v in rollout_input.items() if k in params or has_var_kw}
    )
    for k, v in (("client", client), ("model", model_name), ("sampling_args", dict(sampling_args))):
        if k in params or has_var_kw:
            kwargs[k] = v
    if "state" in params:
        kwargs["state"] = dict(rollout_input)

    try:
        raw_out = await _maybe_await(rollout_fn(**kwargs))
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        return 0.0, {"prime_error": msg}, msg

    state_dict: dict[str, tp.Any] = {}
    if isinstance(raw_out, tuple) and len(raw_out) == 2:
        raw_comp, raw_state = raw_out
        completion = _coerce_completion_messages(raw_comp)
        if isinstance(raw_state, collections.abc.Mapping):
            state_dict = dict(raw_state)
    elif isinstance(raw_out, collections.abc.Mapping):
        state_dict = dict(raw_out)
        completion = _coerce_completion_messages(state_dict.get("completion"))
    elif raw_out is not None:
        for attr in ("reward", "metrics", "completion", "error", "is_truncated"):
            if hasattr(raw_out, attr):
                state_dict[attr] = getattr(raw_out, attr)
        completion = _coerce_completion_messages(state_dict.get("completion"))
    else:
        completion = []

    if state_dict.get("error"):
        err_str = str(state_dict["error"])
        return 0.0, {"prime_error": err_str}, err_str

    if state_dict.get("reward") is not None:
        reward, metrics = _extract_reward_and_metrics(state_dict, state_dict)
    else:
        reward, metrics = await _score_with_verifiers_rubric(
            vf_env, prompt=prompt, completion=completion, answer=answer, state=state_dict, task=task_name, info=info
        )
    return reward, {"prime_metrics": metrics, "truncated": bool(state_dict.get("is_truncated", False))}, None


@register_environment(["prime_hub", "prime_verifiers", "verifiers"])
class PrimeVerifiersEnvironment(AgenticEnvironment):
    """EasyDeL :class:`AgenticEnvironment` adapter for any Prime Intellect ``verifiers`` environment."""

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
        spec = prime_env if isinstance(prime_env, PrimeHubEnvSpec) else None
        if spec is not None:
            self._slug, self._version = spec.name, prime_env_version or spec.version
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
            self._slug, self._version = (
                _normalize_slug_and_version(str(raw_slug), prime_env_version)
                if raw_slug
                else (str(getattr(vf_env, "env_id", None) or type(vf_env).__name__), prime_env_version)
            )
            self._env_args = dict(prime_env_args or {})
            self._rollout_mode = rollout_mode or prime_rollout_mode
            self._sampling_args = dict(sampling_args or {})
            self._max_turns = int(max_turns) if max_turns is not None else None
            self._split = str(split)

        if vf_env is None:
            check_eval_contamination(self._slug, split=self._split, block_eval_benchmarks=block_eval_benchmarks)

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
        return self._rollout_mode in {"auto", "gateway"}

    @property
    def last_trajectories(self) -> list[OnlineRLTrajectory]:
        return list(self._last_trajectories)

    @property
    def max_steps(self) -> int | None:
        if self._max_turns is not None:
            return int(self._max_turns)
        mt = getattr(self._vf_env, "max_turns", None) if self._vf_env is not None else None
        return mt if isinstance(mt, int) and mt > 0 else None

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

    def _error_reset(self, exc: Exception) -> ResetResult:
        return ResetResult(
            observation=str(self._prompt or ""),
            info={"env_error": True, "discard": True, "env_error_message": f"{type(exc).__name__}: {exc}"},
        )

    def _error_step(self, msg: str, **extra: tp.Any) -> StepResult:
        return StepResult(
            observation="",
            reward=0.0,
            terminated=True,
            truncated=False,
            info={"prime_env": self._slug, "env_error": True, "discard": True, "env_error_message": msg, **extra},
        )

    def _scored_step(
        self, vf_env: tp.Any, *, observation: str = "", terminated: bool = True, truncated: bool = False
    ) -> StepResult:
        reward, metrics = self._score_current_trajectory(vf_env)
        return StepResult(
            observation=observation,
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
        )

    def reset(self, seed: int | None = None) -> ResetResult:
        self._last_trajectories, self._turn, self._closed = [], 0, False
        try:
            vf_env = self._ensure_vf_env()
        except Exception as exc:
            return self._error_reset(exc)
        self._prompt_messages = _normalize_prompt_messages(
            self._prompt, system_prompt=getattr(vf_env, "system_prompt", None)
        )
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
        if callable(setup_state := getattr(vf_env, "setup_state", None)):
            try:
                updated = _run_async(_maybe_await(setup_state(self._state)), timeout=self._rollout_timeout)
                if isinstance(updated, collections.abc.Mapping):
                    self._state = dict(updated)
            except Exception as exc:
                return self._error_reset(exc)
        obs: tp.Any = self._prompt_messages if isinstance(self._prompt, list) else self._prompt
        if not obs and self._prompt_messages:
            obs = self._prompt_messages[-1].get("content", "")
        return ResetResult(observation=obs, info={"prime_env": self._slug, "env_error": False})

    def _step_via_gateway(self) -> StepResult:
        assert self._gateway is not None
        vf_env = self._ensure_vf_env()
        _ep_id, api_key = self._gateway.open_episode()
        base_url = getattr(self._gateway, "advertised_base_url_v1", None) or self._gateway.base_url_v1
        model_name = self._gateway.model_name
        infra_err: str | None = None
        reward, extra_info = 0.0, {}

        async def _execute_episode() -> tuple[float, dict[str, tp.Any], str | None]:
            if callable(getattr(vf_env, "run_episode", None)) and callable(getattr(vf_env, "serving", None)):
                vf_task = self._vf_v1_task
                if vf_task is None and callable(task_cls := getattr(vf_env, "_task_cls", None)):
                    vf_task = task_cls(
                        {"prompt": self._prompt_messages or self._prompt, "answer": self._answer, "info": self._info}
                    )
                return await _run_verifiers_v1_episode_via_gateway(
                    vf_env,
                    vf_task=vf_task,
                    base_url=base_url,
                    api_key=api_key,
                    model_name=model_name,
                    sampling_args=self._sampling_args,
                )
            client = _build_gateway_async_client(base_url=base_url, api_key=api_key, timeout=self._rollout_timeout)
            try:
                return await _run_verifiers_rollout_via_gateway(
                    vf_env,
                    client=client,
                    model_name=model_name,
                    prompt=self._prompt_messages or self._prompt,
                    answer=self._answer,
                    info=self._info,
                    task_name=self._task_name,
                    sampling_args=self._sampling_args,
                )
            finally:
                if callable(close_fn := getattr(client, "close", None)):
                    try:
                        await _maybe_await(close_fn())
                    except Exception:
                        pass

        try:
            reward, extra_info, infra_err = _run_async(_execute_episode(), timeout=self._rollout_timeout)
        except Exception as exc:
            infra_err = f"{type(exc).__name__}: {exc}"
        finally:
            self._last_trajectories, gw_meta = self._gateway.finalize_episode(
                api_key, reward=0.0 if infra_err else float(reward), subagent_mode=self._subagent_mode
            )

        if infra_err is not None:
            return self._error_step(infra_err, **extra_info)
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
        if self._max_turns == 1 or not callable(getattr(vf_env, "env_response", None)):
            return False
        mt = getattr(vf_env, "max_turns", None)
        if isinstance(mt, int) and mt <= 1:
            return False
        return not ("singleturn" in type(vf_env).__name__.lower() and not (isinstance(mt, int) and mt > 1))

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
                self._prompt_messages = _normalize_prompt_messages(
                    self._prompt, system_prompt=getattr(vf_env, "system_prompt", None)
                )
            self._completion_messages = [{"role": "assistant", "content": str(completion)}]
            return self._scored_step(vf_env)
        except Exception as exc:
            return self._error_step(f"{type(exc).__name__}: {exc}")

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
                return self._scored_step(vf_env)

            is_completed_fn = getattr(vf_env, "is_completed", None)
            if callable(is_completed_fn) and bool(
                _run_async(_maybe_await(is_completed_fn(self._messages, self._state)), timeout=self._rollout_timeout)
            ):
                return self._scored_step(vf_env)
            if (max_t := self.max_steps) is not None and self._turn >= max_t:
                return self._scored_step(vf_env, terminated=False, truncated=True)

            raw_resp = _run_async(
                _maybe_await(vf_env.env_response(self._messages, self._state)), timeout=self._rollout_timeout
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
                    _run_async(_maybe_await(is_completed_fn(self._messages, self._state)), timeout=self._rollout_timeout)
                )
            if state_done or not resp_msgs:
                return self._scored_step(vf_env, observation=obs_text)
            return StepResult(
                observation=obs_text,
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"prime_env": self._slug, "turn": self._turn, "env_error": False},
            )
        except Exception as exc:
            return self._error_step(f"{type(exc).__name__}: {exc}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._vf_env is not None and callable(cleanup := getattr(self._vf_env, "cleanup_state", None)):
            try:
                _run_async(_maybe_await(cleanup(self._state)), timeout=10.0)
            except Exception:
                pass


class PrimeHubEnvironments(ShardedDataSource[dict[str, tp.Any]]):
    """Dynamic, weighted Prime Intellect Environments Hub data source and trainer bridge."""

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

        raw_list = [envs] if isinstance(envs, (PrimeHubEnvSpec, str, collections.abc.Mapping)) else list(envs)
        if not raw_list:
            raise ValueError("PrimeHubEnvironments requires at least one Hub environment specification.")
        for item in raw_list:
            self.add_env(item)

    @property
    def environment_name(self) -> str:
        with self._lock:
            return f"prime_hub:{self._specs[0].name}" if len(self._specs) == 1 else f"prime_hub({len(self._specs)})"

    @property
    def uses_tito_gateway(self) -> bool:
        return self._rollout_mode in {"auto", "gateway"}

    @property
    def specs(self) -> tuple[PrimeHubEnvSpec, ...]:
        with self._lock:
            return tuple(self._specs)

    def list_envs(self) -> list[str]:
        with self._lock:
            return [s.full_name for s in self._specs]

    def add_env(
        self, env: PrimeHubEnvSpec | str | tuple[str, float] | collections.abc.Mapping[str, tp.Any]
    ) -> PrimeHubEnvSpec:
        """Add or replace a Prime Hub environment in this mixture."""
        if isinstance(env, str) and (shorthand := parse_prime_hub_shorthand(env)) is not None:
            added: PrimeHubEnvSpec | None = None
            for sub in shorthand:
                added = self.add_env(sub)
            assert added is not None
            return added
        spec = PrimeHubEnvSpec.from_any(
            env, default_split=self._split, default_rollout_mode=self._rollout_mode, default_max_turns=self._max_turns
        )
        check_eval_contamination(
            spec.name,
            split=spec.split,
            block_eval_benchmarks=self._block_eval_benchmarks,
            blocked_names=self._blocked_eval_envs,
        )
        with self._lock:
            self._specs = [s for s in self._specs if s.name != spec.name] + [spec]
            self._emitted_per_env.setdefault(spec.name, 0)
        return spec

    def remove_env(self, name: str) -> bool:
        norm_name, _ = _normalize_slug_and_version(name)
        with self._lock:
            before = len(self._specs)
            self._specs = [s for s in self._specs if s.name != norm_name]
            self._loaded_envs.pop(norm_name, None)
            self._cached_rows.pop(norm_name, None)
            return len(self._specs) < before

    def set_weights(self, weights: collections.abc.Mapping[str, float]) -> None:
        with self._lock:
            self._specs = [
                dataclasses.replace(s, weight=float(new_w))
                if (new_w := weights.get(s.name, weights.get(s.full_name))) is not None
                else s
                for s in self._specs
            ]

    def _get_spec(self, slug: str) -> PrimeHubEnvSpec | None:
        norm_slug, _ = _normalize_slug_and_version(slug)
        with self._lock:
            return next((s for s in self._specs if s.name == norm_slug), None)

    def _load_spec_env(self, spec: PrimeHubEnvSpec) -> tp.Any:
        with self._lock:
            if (existing := self._loaded_envs.get(spec.name)) is not None:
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
            if (cached := self._cached_rows.get(spec.name)) is not None:
                return cached
        raw_rows = _extract_vf_dataset(self._load_spec_env(spec), split=spec.split, max_examples=spec.max_examples)
        normalized: list[dict[str, tp.Any]] = []
        for idx, row in enumerate(raw_rows):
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
                "task_id": str(row.get("task_id") or row.get("id") or f"{spec.name}:{spec.split}:{idx}"),
                "prompt": row.get("prompt", row.get("question", row.get("problem_statement", ""))),
                "answer": row.get("answer", ""),
                "info": info_dict,
                "task": str(row.get("task") or spec.name),
                "__source__": spec.name,
            }
            if self._task_filter is None or self._task_filter(item):
                normalized.append(item)
        with self._lock:
            self._cached_rows[spec.name] = normalized
        return normalized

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
        return ShardInfo(
            shard_id=idx, shard_name=shard_name, num_rows=len(cached) if cached is not None else spec.max_examples
        )

    def open_shard(self, shard_name: str) -> collections.abc.Iterator[dict[str, tp.Any]]:
        slug = shard_name.removeprefix("prime_hub:")
        if (spec := self._get_spec(slug)) is None:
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
            yielded = 0
            for idx in order:
                row = rows[idx]
                if self._difficulty is not None and not self._difficulty.is_admissible(str(row["task_id"])):
                    continue
                yield dict(row)
                emitted += 1
                yielded += 1
                with self._lock:
                    self._emitted_per_env[spec.name] = self._emitted_per_env.get(spec.name, 0) + 1
                if self._max_tasks is not None and emitted >= self._max_tasks:
                    return
            if not self._cycle or yielded == 0:
                return

    def _hydrate_pool(
        self,
        spec: PrimeHubEnvSpec,
        rng: random.Random,
        pools: dict[str, list[dict[str, tp.Any]]],
        cursors: dict[str, int],
        exhausted: set[str],
    ) -> None:
        rows = list(self._load_spec_rows(spec))
        if self._shuffle:
            rng.shuffle(rows)
        if rows:
            pools[spec.name], cursors[spec.name] = rows, 0
        else:
            exhausted.add(spec.name)

    def __iter__(self) -> collections.abc.Iterator[dict[str, tp.Any]]:
        """Yield weighted, deterministically mixed task rows across configured Prime Hub envs."""
        with self._lock:
            active_specs = list(self._specs)
        if not active_specs:
            return
        rng = random.Random(self._seed)
        pools: dict[str, list[dict[str, tp.Any]]] = {}
        cursors: dict[str, int] = {}
        exhausted: set[str] = set()
        for spec in active_specs:
            self._hydrate_pool(spec, rng, pools, cursors, exhausted)
        if not pools:
            return

        emitted = 0
        while True:
            with self._lock:
                for s in self._specs:
                    if s.name not in exhausted and s.name not in pools:
                        self._hydrate_pool(s, rng, pools, cursors, exhausted)
                live_specs = [s for s in self._specs if s.name in pools and s.name not in exhausted]
            if not live_specs:
                return
            chosen = rng.choices(live_specs, weights=[s.weight for s in live_specs], k=1)[0]
            pool = pools[chosen.name]

            found_row: dict[str, tp.Any] | None = None
            for _ in range(len(pool)):
                cur = cursors[chosen.name]
                if cur >= len(pool):
                    if not self._cycle:
                        exhausted.add(chosen.name)
                        break
                    if self._shuffle:
                        rng.shuffle(pool)
                    cur = 0
                cand = pool[cur]
                cursors[chosen.name] = cur + 1
                if self._difficulty is None or self._difficulty.is_admissible(str(cand["task_id"])):
                    found_row = cand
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

    def make_environment(
        self, task: collections.abc.Mapping[str, tp.Any] | None = None, **overrides: tp.Any
    ) -> PrimeVerifiersEnvironment:
        """Instantiate a :class:`PrimeVerifiersEnvironment` for one task row."""
        row = {**(dict(task) if task is not None else {}), **overrides}
        slug = str(row.get("prime_env") or self.specs[0].name)
        spec = self._get_spec(slug) or PrimeHubEnvSpec.from_any(
            slug, default_split=self._split, default_rollout_mode=self._rollout_mode, default_max_turns=self._max_turns
        )
        eff_mode = tp.cast(
            PrimeRolloutMode, row.get("rollout_mode") or row.get("prime_rollout_mode") or spec.rollout_mode
        )
        return PrimeVerifiersEnvironment(
            prime_env=spec,
            prompt=row.get("prompt", ""),
            answer=row.get("answer", ""),
            info=row.get("info") if isinstance(row.get("info"), collections.abc.Mapping) else {},
            task=str(row.get("task") or spec.name),
            rollout_mode=eff_mode,
            sampling_args={**self._sampling_args, **spec.sampling_args, **dict(row.get("sampling_args") or {})},
            max_turns=row.get("max_turns", spec.max_turns or self._max_turns),
            auto_install=self._auto_install,
            install_timeout=self._install_timeout,
            block_eval_benchmarks=self._block_eval_benchmarks,
            split=spec.split,
            gateway=row.get("gateway"),
            vf_env=self._load_spec_env(spec),
            vf_v1_task=row.get("_vf_v1_task"),
            env_loader=self._env_loader,
        )

    def as_factory(self, **defaults: tp.Any) -> tp.Callable[..., PrimeVerifiersEnvironment]:
        """Return a trainer-compatible ``environment_factory(**task)`` callable."""
        base_defaults = dict(defaults)

        def _factory(
            task: collections.abc.Mapping[str, tp.Any] | None = None, **kwargs: tp.Any
        ) -> PrimeVerifiersEnvironment:
            return self.make_environment({**base_defaults, **(dict(task) if task else {}), **kwargs})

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
        limit = max(0, int(n))
        return {spec.name: [dict(r) for r in self._load_spec_rows(spec)[:limit]] for spec in self.specs}

    def stats(self) -> dict[str, tp.Any]:
        """Return current weights, loaded/emitted counts, and difficulty tracker stats."""
        with self._lock:
            out: dict[str, tp.Any] = {
                "envs": [
                    {
                        "name": s.full_name,
                        "weight": s.weight,
                        "split": s.split,
                        "loaded_rows": len(self._cached_rows.get(s.name, ())),
                        "emitted": self._emitted_per_env.get(s.name, 0),
                    }
                    for s in self._specs
                ],
                "rollout_mode": self._rollout_mode,
                "block_eval_benchmarks": self._block_eval_benchmarks,
            }
        if self._difficulty is not None:
            out["difficulty"] = self._difficulty.summary()
        return out

    def to_config(self) -> dict[str, tp.Any]:
        """Serialize this Hub mixture into a JSON/YAML-safe dictionary."""
        with self._lock:
            cfg: dict[str, tp.Any] = {
                "type": "prime_hub",
                "envs": [s.to_dict() for s in self._specs],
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
            return cls(envs=parsed if parsed is not None else [config], **overrides)
        if isinstance(config, collections.abc.Mapping):
            payload = dict(config)
            payload.pop("type", None)
            if "envs" in payload or "prime_hub_envs" in payload:
                payload.pop("name", None)
            envs = payload.pop("envs", None)
            if envs is None:
                envs = payload.pop("prime_hub_envs", None)
            if envs is None and "name" in payload:
                envs, payload = [payload], {}
            if envs is None:
                raise ValueError(f"Prime Hub config mapping must contain 'envs' or 'name'; got {config!r}.")
            return cls(envs=envs, **{**payload, **overrides})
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
