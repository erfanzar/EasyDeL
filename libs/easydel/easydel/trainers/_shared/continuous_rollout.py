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
"""Shared heterogeneous continuous-batching and lockstep rollout primitives for trainers."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import copy
import dataclasses
import enum
import inspect
import json
import math
import threading
import time
import typing as tp
import uuid

import jax
import numpy as np
from eformer.loggings import get_logger

from . import esurge_generation

logger = get_logger(__name__)

_T = tp.TypeVar("_T")
_ItemT = tp.TypeVar("_ItemT")
_ResT = tp.TypeVar("_ResT")


class TurnTimeoutError(RuntimeError):
    """Raised when a single continuous-rollout turn exceeds ``turn_timeout_seconds``."""

    def __init__(self, timeout_seconds: float, request_id: str | None = None) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.request_id = request_id
        suffix = f" (req_id={request_id})" if request_id else ""
        super().__init__(f"Continuous rollout turn timed out after {self.timeout_seconds:.1f}s{suffix}.")


class SessionCutoffError(RuntimeError):
    """Raised when a continuous-rollout turn is aborted by session straggler/ready-group cutoff."""

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason or "straggler_cutoff"
        super().__init__(f"Continuous rollout turn aborted by session cutoff ({self.reason}).")


def env_uses_container(env: tp.Any) -> bool:
    """Return whether ``env`` executes inside a container runtime (Kiri or Docker)."""
    from easydel.environments.runtime import ContainerSandboxSession

    if getattr(env, "_backend", "local") in {"kiri", "docker"} or isinstance(
        getattr(env, "_session", None), ContainerSandboxSession
    ):
        return True
    env_args = getattr(env, "_env_args", None)
    if not isinstance(env_args, collections.abc.Mapping):
        return False
    agent = env_args.get("agent")
    for cand in (env_args.get("runtime"), agent.get("runtime") if isinstance(agent, collections.abc.Mapping) else None):
        if isinstance(cand, str) and cand.strip().lower() in {"kiri", "docker"}:
            return True
        if isinstance(cand, collections.abc.Mapping) and str(cand.get("type", "")).strip().lower() in {"kiri", "docker"}:
            return True
    return False


def is_gateway_environment(env: tp.Any) -> bool:
    """Return ``True`` when ``env`` runs via a TITO HTTP gateway rather than direct ``reset``/``step``."""
    if env is None:
        return False
    if bool(getattr(env, "uses_tito_gateway", False)):
        return True
    try:
        from easydel.environments.harnesses import HarnessEnvironment

        return isinstance(env, HarnessEnvironment)
    except Exception:
        return False


def _engine_accepts_request_id(esurge: tp.Any) -> bool:
    gen_fn = getattr(esurge, "generate", None)
    if not callable(gen_fn):
        return False
    try:
        params = inspect.signature(gen_fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "request_id" for p in params)


def _abort_esurge_request(esurge: tp.Any, request_id: str) -> None:
    if callable(abort_fn := getattr(esurge, "abort_request", None)):
        try:
            abort_fn(request_id)
        except Exception:
            pass


def start_tito_gateway_for_envs(
    envs: collections.abc.Sequence[tp.Any],
    *,
    generate_fn: collections.abc.Callable[..., tp.Any],
    encode_messages_fn: collections.abc.Callable[[list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None], list[int]],
    model_name: str = "easydel-rl-policy",
    max_context_tokens: int | None = None,
    gateway_flags: collections.abc.Sequence[bool] | None = None,
) -> tp.Any:
    """Start a :class:`HarnessTITOGateway` and attach it to gateway environments in ``envs``."""
    from easydel.environments.harnesses import HarnessTITOGateway

    flags = list(gateway_flags) if gateway_flags is not None else [True] * len(envs)
    uses_container = any(flag and env_uses_container(env) for env, flag in zip(envs, flags, strict=True))
    adv_host: str | None = None
    if uses_container:
        import socket as _socket

        try:
            adv_host = _socket.gethostbyname(_socket.gethostname())
        except Exception:
            adv_host = "host.docker.internal"
    gateway = HarnessTITOGateway(
        generate_fn=generate_fn,
        encode_messages_fn=encode_messages_fn,
        model_name=str(model_name),
        host="0.0.0.0" if uses_container else "127.0.0.1",
        advertise_host=adv_host,
        max_context_tokens=max_context_tokens,
    ).start()
    for env, flag in zip(envs, flags, strict=True):
        if flag and getattr(env, "_gateway", None) is None:
            env._gateway = gateway
    return gateway


@dataclasses.dataclass(frozen=True)
class ContinuousTurnOutput:
    """Normalized output of a single concurrent turn submitted to :class:`ContinuousRolloutSession`."""

    token_ids: list[int]
    text: str
    raw_text: str
    logprobs: list[float] | None
    finish_reason: str | None
    request_output: tp.Any = None


class ContinuousRolloutSession:
    """Thread-safe concurrent eSurge continuous-batching session shared across trainers."""

    def __init__(
        self,
        esurge: tp.Any,
        base_sampling_params: tp.Any,
        *,
        pad_token_id: int = 0,
        total_length_bound: int | None = None,
        turn_timeout_seconds: float | None = None,
        straggler_cutoff_ratio: float | None = None,
        straggler_grace_seconds: float = 15.0,
        decode_raw_fn: collections.abc.Callable[[list[int]], str] | None = None,
        decode_fn: collections.abc.Callable[[list[int]], str] | None = None,
        resolve_turn_max_tokens_fn: collections.abc.Callable[[int], int | None] | None = None,
        request_prefix: str = "ed-cb",
    ) -> None:
        self.esurge = esurge
        self.base_sampling_params = base_sampling_params
        self.pad_token_id = int(pad_token_id)
        self.total_length_bound = int(total_length_bound) if total_length_bound is not None else None
        self.turn_timeout_seconds = (
            float(turn_timeout_seconds) if turn_timeout_seconds is not None and float(turn_timeout_seconds) > 0 else None
        )
        self.straggler_cutoff_ratio = float(straggler_cutoff_ratio) if straggler_cutoff_ratio is not None else None
        self.straggler_grace_seconds = max(0.0, float(straggler_grace_seconds or 0.0))
        self._decode_raw_fn = decode_raw_fn
        self._decode_fn = decode_fn
        self._resolve_turn_max_tokens_fn = resolve_turn_max_tokens_fn
        self._request_prefix = str(request_prefix)
        self._accepts_request_id = _engine_accepts_request_id(esurge)

        self.stop_event = threading.Event()
        self.state_lock = threading.Lock()
        self.active_req_ids: set[str] = set()
        self.aborted_turns_count = 0
        self.timed_out_turns_count = 0
        self.aborted_stragglers_count = 0
        self._grace_timer: threading.Timer | None = None
        self._gateway: tp.Any = None

    def _decode_raw(self, token_ids: list[int]) -> str:
        fn = self._decode_raw_fn if callable(self._decode_raw_fn) else self._decode_fn
        return str(fn(token_ids)) if callable(fn) else ""

    def _decode_clean(self, token_ids: list[int]) -> str:
        fn = self._decode_fn if callable(self._decode_fn) else self._decode_raw_fn
        return str(fn(token_ids)) if callable(fn) else ""

    def trigger_cutoff(
        self,
        reason: str,
        *,
        unfinished_count: int = 0,
        extra_cleanup: collections.abc.Callable[[], None] | None = None,
    ) -> None:
        """Signal all inflight workers to stop and abort every active eSurge request."""
        with self.state_lock:
            if self.stop_event.is_set():
                return
            self.stop_event.set()
            req_ids = list(self.active_req_ids)
            if unfinished_count > 0:
                self.aborted_stragglers_count = max(self.aborted_stragglers_count, int(unfinished_count))
        if unfinished_count > 0 or req_ids:
            logger.info(
                "Continuous-batching early cutoff (%s): aborting %d straggler(s) and %d active request(s).",
                reason,
                int(unfinished_count),
                len(req_ids),
            )
        for rid in req_ids:
            _abort_esurge_request(self.esurge, rid)
        if callable(extra_cleanup):
            try:
                extra_cleanup()
            except Exception:
                pass

    def arm_straggler_cutoff(
        self,
        completed_count: int,
        total_count: int,
        *,
        extra_cleanup: collections.abc.Callable[[], None] | None = None,
        unfinished_count_fn: collections.abc.Callable[[], int] | None = None,
    ) -> None:
        """Check ``straggler_cutoff_ratio`` and immediately cut off or arm the grace timer."""
        ratio = self.straggler_cutoff_ratio
        if ratio is None or total_count <= 0:
            return
        threshold = math.ceil(total_count * ratio)
        trigger_now = arm_timer = False
        with self.state_lock:
            if not self.stop_event.is_set() and self._grace_timer is None and threshold <= completed_count < total_count:
                trigger_now = self.straggler_grace_seconds <= 0.0
                arm_timer = not trigger_now

        def _fire() -> None:
            remaining = (
                int(unfinished_count_fn()) if callable(unfinished_count_fn) else max(0, total_count - completed_count)
            )
            self.trigger_cutoff(
                f"straggler_cutoff_ratio={ratio}", unfinished_count=remaining, extra_cleanup=extra_cleanup
            )

        if trigger_now:
            _fire()
        elif arm_timer:
            timer = threading.Timer(self.straggler_grace_seconds, _fire)
            timer.daemon = True
            with self.state_lock:
                if self._grace_timer is None and not self.stop_event.is_set():
                    self._grace_timer = timer
                    timer.start()

    def _run_esurge_call(self, req_id: str, gen_kwargs: dict[str, tp.Any], label: str) -> tuple[tp.Any, bool]:
        """Submit ``gen_kwargs`` to ``esurge.generate`` with timeout and active-request bookkeeping."""
        timed_out = [False]
        timer: threading.Timer | None = None
        if self.turn_timeout_seconds is not None:

            def _on_timeout() -> None:
                timed_out[0] = True
                with self.state_lock:
                    self.aborted_turns_count += 1
                    self.timed_out_turns_count += 1
                    cur = self.timed_out_turns_count
                if cur <= 3 or cur % 16 == 0:
                    logger.warning(
                        "Continuous rollout %s timed out after %.1fs (req_id=%s, timed_out_turns=%d); "
                        "raise turn_timeout_seconds if long generations are expected.",
                        label,
                        self.turn_timeout_seconds,
                        req_id,
                        cur,
                    )
                _abort_esurge_request(self.esurge, req_id)

            timer = threading.Timer(self.turn_timeout_seconds, _on_timeout)
            timer.daemon = True
            timer.start()

        try:
            if self._accepts_request_id:
                gen_kwargs["request_id"] = [req_id]
            return self.esurge.generate(**gen_kwargs), timed_out[0]
        finally:
            if timer is not None:
                timer.cancel()
            with self.state_lock:
                self.active_req_ids.discard(req_id)

    def generate_raw(
        self,
        context_tokens: collections.abc.Sequence[int],
        *,
        prompt_text: str = "",
        sampling_params: tp.Any | None = None,
        max_tokens: int | None = None,
        skip_detokenize_if_no_stop: bool = True,
        use_tqdm: bool = False,
        reject_on_overflow: bool = False,
    ) -> ContinuousTurnOutput:
        """Submit one token-ID generation turn concurrently to the live eSurge engine."""
        if self.stop_event.is_set():
            raise SessionCutoffError()

        tok_list = [int(t) for t in context_tokens]
        if (
            self.total_length_bound is not None
            and self.total_length_bound > 0
            and len(tok_list) >= self.total_length_bound
        ):
            if reject_on_overflow:
                from easydel.environments.harnesses import ContextLengthExceededError

                raise ContextLengthExceededError(
                    prompt_tokens=len(tok_list), max_context_tokens=int(self.total_length_bound)
                )
            clipped = (
                tok_list[-(self.total_length_bound - 1) :]
                if self.total_length_bound > 1
                else (tok_list or [self.pad_token_id])
            )
        else:
            clipped = tok_list or [self.pad_token_id]

        turn_sp = copy.copy(sampling_params if sampling_params is not None else self.base_sampling_params)
        turn_sp.n = 1
        if getattr(turn_sp, "logprobs", None) is None:
            turn_sp.logprobs = 0
        if skip_detokenize_if_no_stop and not getattr(turn_sp, "stop", None):
            turn_sp.detokenize = False
        if max_tokens is not None:
            turn_sp.max_tokens = int(max_tokens)
        elif (
            callable(self._resolve_turn_max_tokens_fn)
            and (clamped := self._resolve_turn_max_tokens_fn(len(clipped))) is not None
        ):
            turn_sp.max_tokens = int(clamped)

        req_id = f"{self._request_prefix}-{uuid.uuid4().hex}"
        with self.state_lock:
            if self.stop_event.is_set():
                raise SessionCutoffError()
            self.active_req_ids.add(req_id)

        outputs, timed_out = self._run_esurge_call(
            req_id,
            {
                "prompts": [prompt_text],
                "sampling_params": turn_sp,
                "use_tqdm": bool(use_tqdm),
                "prompt_token_ids": [clipped],
            },
            "turn",
        )
        if timed_out:
            raise TurnTimeoutError(self.turn_timeout_seconds or 0.0, request_id=req_id)
        if self.stop_event.is_set():
            raise SessionCutoffError()
        if not outputs:
            raise RuntimeError("Continuous rollout turn aborted.")
        req_out = outputs[0]
        tok_ids, lps, finish_reason = esurge_generation.extract_completion_tokens_and_logps(
            req_out, max_new_tokens=getattr(turn_sp, "max_tokens", None)
        )
        if finish_reason == "abort":
            raise RuntimeError("eSurge aborted turn.")
        raw_txt = self._decode_raw(tok_ids)
        return ContinuousTurnOutput(
            token_ids=tok_ids,
            text=self._decode_clean(tok_ids) if self._decode_fn is not None else raw_txt,
            raw_text=raw_txt,
            logprobs=lps,
            finish_reason=finish_reason,
            request_output=req_out,
        )

    def generate_request_output(
        self,
        prompt_text: str,
        *,
        prompt_token_ids: list[int] | None = None,
        sampling_params: tp.Any | None = None,
        use_tqdm: bool = False,
    ) -> tp.Any:
        """Submit one single-turn request concurrently and return a ``RequestOutput``."""
        from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput

        req_sp = copy.copy(sampling_params if sampling_params is not None else self.base_sampling_params)
        req_n = max(1, int(getattr(req_sp, "n", 1) or 1))
        req_id = f"{self._request_prefix}-{uuid.uuid4().hex}"

        def _aborted() -> RequestOutput:
            return RequestOutput(
                request_id=req_id,
                prompt=prompt_text,
                prompt_token_ids=list(prompt_token_ids) if prompt_token_ids is not None else [],
                outputs=[
                    CompletionOutput(index=i, text="", token_ids=[], logprobs=[], finish_reason="abort")
                    for i in range(req_n)
                ],
                finished=True,
            )

        with self.state_lock:
            if self.stop_event.is_set():
                return _aborted()
            self.active_req_ids.add(req_id)

        gen_kwargs: dict[str, tp.Any] = {"prompts": [prompt_text], "sampling_params": req_sp, "use_tqdm": bool(use_tqdm)}
        if prompt_token_ids is not None:
            gen_kwargs["prompt_token_ids"] = [list(prompt_token_ids)]
        try:
            outputs, timed_out = self._run_esurge_call(req_id, gen_kwargs, "request")
        except Exception as exc:
            if self.stop_event.is_set():
                return _aborted()
            raise RuntimeError(f"Continuous rollout request {req_id} failed: {exc}") from exc
        if self.stop_event.is_set() or timed_out or not outputs:
            return _aborted()
        return outputs[0]

    def start_tito_gateway(
        self,
        envs: collections.abc.Sequence[tp.Any],
        *,
        parse_output_fn: collections.abc.Callable[[str, list[int], list[float] | None], tp.Any],
        encode_messages_fn: collections.abc.Callable[
            [list[dict[str, tp.Any]], list[dict[str, tp.Any]] | None], list[int]
        ],
        model_name: str = "easydel-rl-policy",
        max_context_tokens: int | None = None,
    ) -> tp.Any | None:
        """Start an on-demand :class:`HarnessTITOGateway` if any env in ``envs`` uses TITO gateway mode."""
        is_gw_flags = [is_gateway_environment(env) for env in envs]
        if not any(is_gw_flags):
            return None
        reject_overflow = max_context_tokens is not None

        def _gw_generate(context_tokens, _messages, _tools):
            turn = self.generate_raw(context_tokens, reject_on_overflow=reject_overflow)
            return parse_output_fn(turn.raw_text, turn.token_ids, turn.logprobs)

        self._gateway = start_tito_gateway_for_envs(
            envs,
            generate_fn=_gw_generate,
            encode_messages_fn=encode_messages_fn,
            model_name=model_name,
            max_context_tokens=max_context_tokens,
            gateway_flags=is_gw_flags,
        )
        return self._gateway

    def drain_and_close(self, *, drain_timeout_s: float = 10.0) -> None:
        """Cancel timers, close any active TITO gateway, abort stray requests, and drain eSurge."""
        with self.state_lock:
            timer, self._grace_timer = self._grace_timer, None
            stray_rids = list(self.active_req_ids)
        if timer is not None:
            timer.cancel()
        if self._gateway is not None:
            try:
                self._gateway.close()
            except Exception:
                pass
            self._gateway = None
        for rid in stray_rids:
            _abort_esurge_request(self.esurge, rid)
        deadline = time.monotonic() + max(0.0, float(drain_timeout_s))
        while (
            getattr(self.esurge, "num_running_requests", 0) > 0 or getattr(self.esurge, "num_pending_requests", 0) > 0
        ) and time.monotonic() < deadline:
            time.sleep(0.02)

    def metrics(self, prefix: str = "rollout") -> dict[str, float]:
        """Return scalar continuous-batching counters keyed under ``prefix``."""
        return {
            f"{prefix}/continuous_batching": 1.0,
            f"{prefix}/aborted_turns": float(self.aborted_turns_count),
            f"{prefix}/timed_out_turns": float(self.timed_out_turns_count),
            f"{prefix}/aborted_stragglers": float(self.aborted_stragglers_count),
        }


def _broadcast_bytes_from_leader(data: bytes | None) -> bytes:
    from jax.experimental import multihost_utils

    is_leader = jax.process_index() == 0
    length = len(data) if (is_leader and data is not None) else 0
    synced_len = int(np.asarray(multihost_utils.broadcast_one_to_all(np.asarray([length], dtype=np.int32)))[0])
    if synced_len <= 0:
        return b""
    buf = (
        np.frombuffer(data, dtype=np.uint8).copy()
        if (is_leader and data is not None)
        else np.zeros((synced_len,), dtype=np.uint8)
    )
    return np.asarray(multihost_utils.broadcast_one_to_all(buf)).tobytes()


def run_coordinated_esurge_session(
    esurge: tp.Any,
    *,
    leader_fn: collections.abc.Callable[[], _T],
    serialize_fn: collections.abc.Callable[[_T], bytes],
    deserialize_fn: collections.abc.Callable[[bytes], _T],
    is_multihost: bool | None = None,
) -> _T:
    """Execute ``leader_fn`` on rank 0 while ZMQ worker ranks replay eSurge steps and sync results."""
    if not ((jax.process_count() > 1) if is_multihost is None else bool(is_multihost)):
        return leader_fn()
    from jax.experimental import multihost_utils

    bcast_status = lambda v: int(np.asarray(multihost_utils.broadcast_one_to_all(np.asarray([v], dtype=np.int32)))[0])  # noqa: E731
    if not bool(getattr(esurge, "is_coordination_leader", jax.process_index() == 0)):
        esurge.wait_for_shutdown()
        esurge.pause()
        if bcast_status(0) != 0:
            err_msg = _broadcast_bytes_from_leader(None).decode("utf-8", errors="replace")
            raise RuntimeError(f"Continuous-batching rollout aborted on leader: {err_msg or 'unknown error'}")
        return deserialize_fn(_broadcast_bytes_from_leader(None))

    paused = False
    try:
        result = leader_fn()
        esurge.pause()
        paused = True
        payload = serialize_fn(result)
    except BaseException as exc:
        if not paused:
            try:
                esurge.pause()
            except Exception:
                pass
        bcast_status(-1)
        _broadcast_bytes_from_leader(f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace"))
        raise
    bcast_status(0)
    _broadcast_bytes_from_leader(payload)
    return result


def _to_jsonable(value: tp.Any, _seen: set[int] | None = None) -> tp.Any:
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        return _to_jsonable(value.value, _seen)
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return _to_jsonable(value.item(), _seen)
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist(), _seen)
    obj_id = id(value)
    seen = set() if _seen is None else _seen
    if obj_id in seen:
        return str(value)
    seen.add(obj_id)
    try:
        if callable(model_dump := getattr(value, "model_dump", None)):
            try:
                return _to_jsonable(model_dump(mode="json"), seen)
            except TypeError:
                return _to_jsonable(model_dump(), seen)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            try:
                return _to_jsonable(dataclasses.asdict(value), seen)
            except Exception:
                return {f.name: _to_jsonable(getattr(value, f.name), seen) for f in dataclasses.fields(value)}
        if isinstance(value, collections.abc.Mapping):
            return {str(k): _to_jsonable(v, seen) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)) or (
            isinstance(value, collections.abc.Sequence) and not isinstance(value, (str, bytes, bytearray))
        ):
            return [_to_jsonable(v, seen) for v in value]
        if callable(tolist := getattr(value, "tolist", None)):
            try:
                return _to_jsonable(tolist(), seen)
            except Exception:
                pass
        if hasattr(value, "__dict__") and not isinstance(value, type):
            attrs = {str(k): _to_jsonable(v, seen) for k, v in vars(value).items() if not str(k).startswith("_")}
            if attrs:
                return attrs
        return str(value)
    finally:
        seen.discard(obj_id)


def _deserialize_tool_calls(raw_tool_calls: tp.Any) -> tp.Any:
    if not isinstance(raw_tool_calls, list):
        return raw_tool_calls
    from easydel.inference.openai_api_modules import ToolCall

    restored: list[tp.Any] = []
    for item in raw_tool_calls:
        if (
            isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and item.get("type") == "function"
            and isinstance(item.get("function"), dict)
            and isinstance(item["function"].get("name"), str)
            and isinstance(item["function"].get("arguments"), str)
        ):
            try:
                restored.append(ToolCall.model_validate(item))
                continue
            except Exception:
                pass
        restored.append(item)
    return restored


def _serialize_logprob_val(val: tp.Any) -> tp.Any:
    lp = getattr(val, "logprob", val)
    try:
        return float(lp)
    except (TypeError, ValueError):
        return _to_jsonable(lp)


def serialize_request_outputs(outputs: collections.abc.Sequence[tp.Any]) -> bytes:
    """Serialize eSurge ``RequestOutput`` objects to UTF-8 JSON bytes for host broadcast."""
    records: list[dict[str, tp.Any]] = []
    for out in outputs:
        comps: list[dict[str, tp.Any]] = []
        for comp in getattr(out, "outputs", None) or ():
            raw_lps = getattr(comp, "logprobs", None)
            ser_lps = (
                [
                    {str(k): _serialize_logprob_val(v) for k, v in e.items()}
                    if isinstance(e, collections.abc.Mapping)
                    else (None if e is None else _serialize_logprob_val(e))
                    for e in raw_lps
                ]
                if raw_lps is not None
                else None
            )
            raw_wvs = getattr(comp, "weight_version_segments", None)
            raw_okv = getattr(comp, "oldest_kv_weight_version", None)
            comps.append(
                {
                    "index": int(getattr(comp, "index", 0) or 0),
                    "text": str(getattr(comp, "text", "") or ""),
                    "token_ids": [int(t) for t in (getattr(comp, "token_ids", None) or ())],
                    "logprobs": ser_lps,
                    "finish_reason": _to_jsonable(getattr(comp, "finish_reason", None)),
                    "reasoning_content": _to_jsonable(getattr(comp, "reasoning_content", None)),
                    "tool_calls": _to_jsonable(getattr(comp, "tool_calls", None)),
                    "raw_text": _to_jsonable(getattr(comp, "raw_text", None)),
                    "weight_version_segments": [[int(s), int(v)] for s, v in raw_wvs] if raw_wvs is not None else None,
                    "oldest_kv_weight_version": int(raw_okv) if raw_okv is not None else None,
                }
            )
        raw_prompt = getattr(out, "prompt", None)
        records.append(
            {
                "request_id": str(getattr(out, "request_id", "") or ""),
                "prompt": "".join(str(p) for p in raw_prompt if p is not None)
                if isinstance(raw_prompt, (list, tuple))
                else str(raw_prompt or ""),
                "prompt_token_ids": esurge_generation._flatten_prompt_token_ids(getattr(out, "prompt_token_ids", None)),
                "finished": bool(getattr(out, "finished", True)),
                "outputs": comps,
            }
        )
    return json.dumps(records, ensure_ascii=False, default=_to_jsonable).encode("utf-8")


def deserialize_request_outputs(payload: bytes) -> list[tp.Any]:
    """Reconstruct eSurge ``RequestOutput`` objects serialized by :func:`serialize_request_outputs`."""
    from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput

    def _restore_key(k: tp.Any) -> tp.Any:
        try:
            return int(k)
        except (TypeError, ValueError):
            return k

    restored: list[RequestOutput] = []
    for rec in json.loads(payload.decode("utf-8")) if payload else []:
        comps: list[CompletionOutput] = []
        for c in rec.get("outputs") or ():
            raw_lps = c.get("logprobs")
            lps = (
                [
                    {_restore_key(k): (float(v) if isinstance(v, (int, float)) else v) for k, v in e.items()}
                    if isinstance(e, dict)
                    else e
                    for e in raw_lps
                ]
                if raw_lps is not None
                else None
            )
            raw_wvs, raw_okv = c.get("weight_version_segments"), c.get("oldest_kv_weight_version")
            comp = CompletionOutput(
                index=int(c.get("index", 0)),
                text=str(c.get("text", "")),
                token_ids=[int(t) for t in (c.get("token_ids") or ())],
                logprobs=lps,
                finish_reason=c.get("finish_reason"),
                weight_version_segments=[(int(s), int(v)) for s, v in raw_wvs] if raw_wvs is not None else None,
                oldest_kv_weight_version=int(raw_okv) if raw_okv is not None else None,
            )
            if c.get("reasoning_content") is not None:
                comp.reasoning_content = c["reasoning_content"]
            if c.get("tool_calls") is not None:
                comp.tool_calls = _deserialize_tool_calls(c["tool_calls"])
            if c.get("raw_text") is not None:
                comp.raw_text = c["raw_text"]
            comps.append(comp)
        restored.append(
            RequestOutput(
                request_id=str(rec.get("request_id", "")),
                prompt=str(rec.get("prompt", "")),
                prompt_token_ids=esurge_generation._flatten_prompt_token_ids(rec.get("prompt_token_ids")),
                outputs=comps,
                finished=bool(rec.get("finished", True)),
            )
        )
    return restored


def run_continuous_prompt_rollout(
    session: ContinuousRolloutSession,
    *,
    prompts: collections.abc.Sequence[str],
    prompt_token_ids: collections.abc.Sequence[list[int]] | None = None,
    sampling_params: tp.Any | None = None,
    per_prompt_sampling_params: collections.abc.Sequence[tp.Any | None] | None = None,
    max_workers: int | None = None,
    use_tqdm: bool = False,
) -> list[tp.Any]:
    """Run a batch of prompts concurrently through ``session`` preserving prompt order."""
    n_prompts = len(prompts)
    if n_prompts == 0:
        return []
    if prompt_token_ids is not None and len(prompt_token_ids) != n_prompts:
        raise ValueError(f"Expected {n_prompts} prompt_token_ids rows, got {len(prompt_token_ids)}.")
    if per_prompt_sampling_params is not None and len(per_prompt_sampling_params) != n_prompts:
        raise ValueError(
            f"Expected {n_prompts} per_prompt_sampling_params entries, got {len(per_prompt_sampling_params)}."
        )

    results: list[tp.Any] = [None] * n_prompts
    completed = 0
    done_lock = threading.Lock()

    def _run_one(idx: int) -> tuple[int, tp.Any]:
        nonlocal completed
        sp = (
            per_prompt_sampling_params[idx]
            if per_prompt_sampling_params is not None and per_prompt_sampling_params[idx] is not None
            else sampling_params
        )
        out = session.generate_request_output(
            prompts[idx],
            prompt_token_ids=prompt_token_ids[idx] if prompt_token_ids is not None else None,
            sampling_params=sp,
            use_tqdm=use_tqdm and n_prompts == 1,
        )
        with done_lock:
            completed += 1
            cur_done = completed
        session.arm_straggler_cutoff(cur_done, n_prompts, unfinished_count_fn=lambda: max(0, n_prompts - completed))
        return idx, out

    workers = max(1, min(int(max_workers or n_prompts), n_prompts))
    if workers == 1:
        return [_run_one(idx)[1] for idx in range(n_prompts)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(_run_one, idx) for idx in range(n_prompts)]):
            idx, out = fut.result()
            results[idx] = out
    return results


def run_heterogeneous_lockstep_partition(
    items: collections.abc.Sequence[_ItemT],
    is_gateway_flags: collections.abc.Sequence[bool],
    *,
    gateway_runner: collections.abc.Callable[[list[int], list[_ItemT]], list[_ResT]],
    step_runner: collections.abc.Callable[[list[int], list[_ItemT]], list[_ResT]],
) -> list[_ResT]:
    """Partition a heterogeneous lockstep wave into gateway and direct-step subsets and reassemble in order."""
    n_items = len(items)
    if n_items != len(is_gateway_flags):
        raise ValueError(f"Expected {n_items} gateway flags, got {len(is_gateway_flags)}.")
    if n_items == 0:
        return []
    gw_idx = [i for i, f in enumerate(is_gateway_flags) if f]
    st_idx = [i for i, f in enumerate(is_gateway_flags) if not f]
    if not st_idx:
        return gateway_runner(gw_idx, [items[i] for i in gw_idx])
    if not gw_idx:
        return step_runner(st_idx, [items[i] for i in st_idx])
    merged: list[_ResT] = [None] * n_items  # type: ignore[list-item]
    for orig, res in zip(gw_idx, gateway_runner(gw_idx, [items[i] for i in gw_idx]), strict=True):
        merged[orig] = res
    for orig, res in zip(st_idx, step_runner(st_idx, [items[i] for i in st_idx]), strict=True):
        merged[orig] = res
    return merged
