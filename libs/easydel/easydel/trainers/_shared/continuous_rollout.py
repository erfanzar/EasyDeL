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

"""Shared heterogeneous continuous-batching and lockstep rollout primitives for ``BaseTrainer``.

Provides reusable, trainer-agnostic rollout orchestration over live eSurge engines so every
trainer in EasyDeL (GRPO, GSPO, DAPO, CISPO, GFPO, RLOO, RLVR, PPO, SAO, OnlineDPO, SDPO,
SDFT, OnPolicyDistillation, GKD, SeqKD, AgentFlow, and ``BaseTrainer.maybe_generate_preview``)
can share:

- :class:`ContinuousRolloutSession`: thread-safe concurrent eSurge request submission with
  per-turn/per-request timeouts, ``straggler_cutoff_ratio`` + grace timers, on-demand
  :class:`~easydel.environments.harnesses.HarnessTITOGateway` lifecycle, and clean drain/pause.
- :func:`run_coordinated_esurge_session`: single-host and multi-host ZMQ leader/worker replay
  with error-safe collective broadcasting.
- :func:`run_continuous_prompt_rollout`: concurrent single-turn prompt rollouts supporting
  homogeneous or heterogeneous per-prompt :class:`~easydel.inference.sampling_params.SamplingParams`,
  per-request timeouts, and straggler cutoffs.
- :func:`run_heterogeneous_lockstep_partition`: lockstep partitioning and order-preserving
  re-assembly for waves mixing TITO-gateway environments and direct-step items.
"""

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


_T = tp.TypeVar("_T")
_ItemT = tp.TypeVar("_ItemT")
_ResT = tp.TypeVar("_ResT")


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
    for candidate in (
        env_args.get("runtime"),
        (env_args.get("agent") or {}).get("runtime")
        if isinstance(env_args.get("agent"), collections.abc.Mapping)
        else None,
    ):
        if isinstance(candidate, str) and candidate.strip().lower() in {"kiri", "docker"}:
            return True
        if isinstance(candidate, collections.abc.Mapping) and str(candidate.get("type", "")).strip().lower() in {
            "kiri",
            "docker",
        }:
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
    """Inspect whether ``esurge.generate`` accepts a ``request_id`` keyword argument."""
    gen_fn = getattr(esurge, "generate", None)
    if not callable(gen_fn):
        return False
    try:
        sig = inspect.signature(gen_fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "request_id":
            return True
    return False


def _abort_esurge_request(esurge: tp.Any, request_id: str) -> None:
    """Best-effort abort of a single inflight eSurge request."""
    abort_fn = getattr(esurge, "abort_request", None)
    if callable(abort_fn):
        try:
            abort_fn(request_id)
        except Exception:
            pass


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
    """Thread-safe concurrent eSurge continuous-batching session shared across trainers.

    Manages inflight request tracking, per-turn timeouts, straggler cutoff timers, on-demand
    :class:`~easydel.environments.harnesses.HarnessTITOGateway` hosting for heterogeneous waves,
    and clean engine draining before multi-host collectives.
    """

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
        self.aborted_turns_count: int = 0
        self.timed_out_turns_count: int = 0
        self.aborted_stragglers_count: int = 0
        self._grace_timer: threading.Timer | None = None
        self._gateway: tp.Any = None

    def _decode_raw(self, token_ids: list[int]) -> str:
        if callable(self._decode_raw_fn):
            return str(self._decode_raw_fn(token_ids))
        if callable(self._decode_fn):
            return str(self._decode_fn(token_ids))
        return ""

    def _decode_clean(self, token_ids: list[int]) -> str:
        if callable(self._decode_fn):
            return str(self._decode_fn(token_ids))
        if callable(self._decode_raw_fn):
            return str(self._decode_raw_fn(token_ids))
        return ""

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
            req_ids_to_abort = list(self.active_req_ids)
            if unfinished_count > 0:
                self.aborted_stragglers_count = max(self.aborted_stragglers_count, int(unfinished_count))
        if unfinished_count > 0 or req_ids_to_abort:
            logger.info(
                "Continuous-batching early cutoff (%s): aborting %d straggler(s) and %d active request(s).",
                reason,
                int(unfinished_count),
                len(req_ids_to_abort),
            )
        for rid in req_ids_to_abort:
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
        should_trigger_now = False
        should_arm_timer = False
        with self.state_lock:
            if (
                not self.stop_event.is_set()
                and self._grace_timer is None
                and completed_count >= threshold
                and completed_count < total_count
            ):
                if self.straggler_grace_seconds <= 0.0:
                    should_trigger_now = True
                else:
                    should_arm_timer = True
        if should_trigger_now:
            remaining = (
                int(unfinished_count_fn()) if callable(unfinished_count_fn) else max(0, total_count - completed_count)
            )
            self.trigger_cutoff(
                f"straggler_cutoff_ratio={ratio}",
                unfinished_count=remaining,
                extra_cleanup=extra_cleanup,
            )
        elif should_arm_timer:

            def _fire() -> None:
                remaining = (
                    int(unfinished_count_fn())
                    if callable(unfinished_count_fn)
                    else max(0, total_count - completed_count)
                )
                self.trigger_cutoff(
                    f"straggler_cutoff_ratio={ratio}",
                    unfinished_count=remaining,
                    extra_cleanup=extra_cleanup,
                )

            timer = threading.Timer(self.straggler_grace_seconds, _fire)
            timer.daemon = True
            with self.state_lock:
                if self._grace_timer is None and not self.stop_event.is_set():
                    self._grace_timer = timer
                    timer.start()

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
        """Submit one token-ID generation turn concurrently to the live eSurge engine.

        Raises ``ContextLengthExceededError`` when ``reject_on_overflow=True`` and
        ``len(context_tokens) >= self.total_length_bound``, or ``RuntimeError`` if the
        session cutoff triggered, the per-turn timeout elapsed, or eSurge returned an
        aborted completion.
        """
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
                    prompt_tokens=len(tok_list),
                    max_context_tokens=int(self.total_length_bound),
                )
            if self.total_length_bound > 1:
                clipped = tok_list[-(self.total_length_bound - 1) :]
            else:
                clipped = tok_list if tok_list else [self.pad_token_id]
        else:
            clipped = tok_list if tok_list else [self.pad_token_id]

        turn_sp = copy.copy(sampling_params if sampling_params is not None else self.base_sampling_params)
        turn_sp.n = 1
        if getattr(turn_sp, "logprobs", None) is None:
            turn_sp.logprobs = 0
        if skip_detokenize_if_no_stop and not getattr(turn_sp, "stop", None):
            turn_sp.detokenize = False
        if max_tokens is not None:
            turn_sp.max_tokens = int(max_tokens)
        elif callable(self._resolve_turn_max_tokens_fn):
            clamped_max = self._resolve_turn_max_tokens_fn(len(clipped))
            if clamped_max is not None:
                turn_sp.max_tokens = int(clamped_max)

        req_id = f"{self._request_prefix}-{uuid.uuid4().hex}"
        with self.state_lock:
            if self.stop_event.is_set():
                raise SessionCutoffError()
            self.active_req_ids.add(req_id)

        timed_out = [False]
        timer: threading.Timer | None = None
        if self.turn_timeout_seconds is not None:

            def _on_timeout() -> None:
                timed_out[0] = True
                with self.state_lock:
                    self.aborted_turns_count += 1
                    self.timed_out_turns_count += 1
                    cur_timeouts = self.timed_out_turns_count
                if cur_timeouts <= 3 or cur_timeouts % 16 == 0:
                    logger.warning(
                        "Continuous rollout turn timed out after %.1fs (req_id=%s, timed_out_turns=%d); "
                        "raise turn_timeout_seconds if long generations are expected.",
                        self.turn_timeout_seconds,
                        req_id,
                        cur_timeouts,
                    )
                _abort_esurge_request(self.esurge, req_id)

            timer = threading.Timer(self.turn_timeout_seconds, _on_timeout)
            timer.daemon = True
            timer.start()

        try:
            gen_kwargs: dict[str, tp.Any] = {
                "prompts": [prompt_text],
                "sampling_params": turn_sp,
                "use_tqdm": bool(use_tqdm),
                "prompt_token_ids": [clipped],
            }
            if self._accepts_request_id:
                gen_kwargs["request_id"] = [req_id]
            if self.stop_event.is_set():
                raise SessionCutoffError()
            outputs = self.esurge.generate(**gen_kwargs)
        finally:
            if timer is not None:
                timer.cancel()
            with self.state_lock:
                self.active_req_ids.discard(req_id)

        if timed_out[0]:
            raise TurnTimeoutError(self.turn_timeout_seconds or 0.0, request_id=req_id)
        if self.stop_event.is_set():
            raise SessionCutoffError()
        if not outputs:
            raise RuntimeError("Continuous rollout turn aborted.")
        req_out = outputs[0]
        tok_ids, lps, finish_reason = esurge_generation.extract_completion_tokens_and_logps(
            req_out,
            max_new_tokens=getattr(turn_sp, "max_tokens", None),
        )
        if finish_reason == "abort":
            raise RuntimeError("eSurge aborted turn.")
        raw_txt = self._decode_raw(tok_ids)
        clean_txt = self._decode_clean(tok_ids) if self._decode_fn is not None else raw_txt
        return ContinuousTurnOutput(
            token_ids=tok_ids,
            text=clean_txt,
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
        """Submit one single-turn request (possibly with ``n > 1``) concurrently and return a ``RequestOutput``.

        Aborted or timed-out requests yield a well-formed ``RequestOutput`` whose completions carry
        ``finish_reason="abort"`` so downstream tensor packing stays shape-consistent.
        """
        from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput

        req_sp = copy.copy(sampling_params if sampling_params is not None else self.base_sampling_params)
        req_n = max(1, int(getattr(req_sp, "n", 1) or 1))
        req_id = f"{self._request_prefix}-{uuid.uuid4().hex}"

        def _aborted_output() -> RequestOutput:
            aborted_logprobs = [] if getattr(req_sp, "logprobs", None) is not None else None
            return RequestOutput(
                request_id=req_id,
                prompt=prompt_text,
                prompt_token_ids=list(prompt_token_ids) if prompt_token_ids is not None else [],
                outputs=[
                    CompletionOutput(
                        index=i,
                        text="",
                        token_ids=[],
                        logprobs=aborted_logprobs,
                        finish_reason="abort",
                    )
                    for i in range(req_n)
                ],
                finished=True,
            )

        with self.state_lock:
            if self.stop_event.is_set():
                return _aborted_output()
            self.active_req_ids.add(req_id)

        timed_out = [False]
        timer: threading.Timer | None = None
        if self.turn_timeout_seconds is not None:

            def _on_timeout() -> None:
                timed_out[0] = True
                with self.state_lock:
                    self.aborted_turns_count += 1
                    self.timed_out_turns_count += 1
                    cur_timeouts = self.timed_out_turns_count
                if cur_timeouts <= 3 or cur_timeouts % 16 == 0:
                    logger.warning(
                        "Continuous rollout request timed out after %.1fs (req_id=%s, timed_out_turns=%d); "
                        "raise turn_timeout_seconds if long generations are expected.",
                        self.turn_timeout_seconds,
                        req_id,
                        cur_timeouts,
                    )
                _abort_esurge_request(self.esurge, req_id)

            timer = threading.Timer(self.turn_timeout_seconds, _on_timeout)
            timer.daemon = True
            timer.start()

        try:
            gen_kwargs: dict[str, tp.Any] = {
                "prompts": [prompt_text],
                "sampling_params": req_sp,
                "use_tqdm": bool(use_tqdm),
            }
            if prompt_token_ids is not None:
                gen_kwargs["prompt_token_ids"] = [list(prompt_token_ids)]
            if self._accepts_request_id:
                gen_kwargs["request_id"] = [req_id]
            if self.stop_event.is_set():
                return _aborted_output()
            outputs = self.esurge.generate(**gen_kwargs)
        except Exception as exc:
            if self.stop_event.is_set() or timed_out[0]:
                return _aborted_output()
            raise RuntimeError(f"Continuous rollout request {req_id} failed: {exc}") from exc
        finally:
            if timer is not None:
                timer.cancel()
            with self.state_lock:
                self.active_req_ids.discard(req_id)

        if self.stop_event.is_set() or timed_out[0] or not outputs:
            return _aborted_output()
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

        from easydel.environments.harnesses import HarnessTITOGateway

        uses_container = any(is_gw and env_uses_container(env) for env, is_gw in zip(envs, is_gw_flags, strict=True))
        bind_host = "0.0.0.0" if uses_container else "127.0.0.1"
        adv_host: str | None = None
        if uses_container:
            import socket as _socket

            try:
                adv_host = _socket.gethostbyname(_socket.gethostname())
            except Exception:
                adv_host = "host.docker.internal"

        reject_overflow = max_context_tokens is not None

        def _gw_generate(
            context_tokens: list[int],
            _messages: list[dict[str, tp.Any]],
            _tools: list[dict[str, tp.Any]] | None,
        ) -> tp.Any:
            turn = self.generate_raw(context_tokens, reject_on_overflow=reject_overflow)
            return parse_output_fn(turn.raw_text, turn.token_ids, turn.logprobs)

        gateway = HarnessTITOGateway(
            generate_fn=_gw_generate,
            encode_messages_fn=encode_messages_fn,
            model_name=str(model_name),
            host=bind_host,
            advertise_host=adv_host,
            max_context_tokens=max_context_tokens,
        ).start()
        self._gateway = gateway
        for env, is_gw in zip(envs, is_gw_flags, strict=True):
            if is_gw and getattr(env, "_gateway", None) is None:
                env._gateway = gateway
        return gateway

    def drain_and_close(self, *, drain_timeout_s: float = 10.0) -> None:
        """Cancel timers, close any active TITO gateway, abort stray requests, and drain eSurge."""
        with self.state_lock:
            self.stop_event.set()
            timer = self._grace_timer
            self._grace_timer = None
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
        while time.monotonic() < deadline:
            with self.state_lock:
                remaining_rids = list(self.active_req_ids)
            running = getattr(self.esurge, "num_running_requests", 0) > 0
            pending = getattr(self.esurge, "num_pending_requests", 0) > 0
            if not remaining_rids and not running and not pending:
                break
            for rid in remaining_rids:
                _abort_esurge_request(self.esurge, rid)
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
    """Broadcast an arbitrary byte payload from rank 0 to all hosts via ``multihost_utils``."""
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
    """Execute ``leader_fn`` on rank 0 while ZMQ worker ranks replay eSurge steps and sync results.

    On single-host setups this invokes ``leader_fn()`` directly without any JAX collectives.
    On multi-host setups, worker ranks call ``esurge.wait_for_shutdown()`` + ``esurge.pause()``
    and receive the serialized return value (or propagated error message) from the leader.
    """
    multihost = (jax.process_count() > 1) if is_multihost is None else bool(is_multihost)
    if not multihost:
        return leader_fn()

    from jax.experimental import multihost_utils

    def _bcast_status(val: int) -> int:
        return int(np.asarray(multihost_utils.broadcast_one_to_all(np.asarray([val], dtype=np.int32)))[0])

    is_leader = bool(getattr(esurge, "is_coordination_leader", jax.process_index() == 0))
    if not is_leader:
        esurge.wait_for_shutdown()
        esurge.pause()
        status = _bcast_status(0)
        if status != 0:
            err_msg = _broadcast_bytes_from_leader(None).decode("utf-8", errors="replace")
            raise RuntimeError(f"Continuous-batching rollout aborted on leader: {err_msg or 'unknown error'}")
        payload = _broadcast_bytes_from_leader(None)
        return deserialize_fn(payload)

    esurge_paused = False
    try:
        result = leader_fn()
        esurge.pause()
        esurge_paused = True
        payload = serialize_fn(result)
    except BaseException as exc:
        if not esurge_paused:
            try:
                esurge.pause()
                esurge_paused = True
            except Exception:
                pass
        _bcast_status(-1)
        _broadcast_bytes_from_leader(f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace"))
        raise

    _bcast_status(0)
    _broadcast_bytes_from_leader(payload)
    return result


def _to_jsonable(value: tp.Any, _seen: set[int] | None = None) -> tp.Any:
    """Recursively convert Pydantic models, dataclasses, enums, namespaces, and arrays into JSON primitives."""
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
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump(mode="json")
            except TypeError:
                dumped = model_dump()
            return _to_jsonable(dumped, seen)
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
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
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
    """Reconstruct OpenAI ``ToolCall`` models from serialized dicts while keeping plain dicts intact."""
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


def serialize_request_outputs(outputs: collections.abc.Sequence[tp.Any]) -> bytes:
    """Serialize a list of eSurge ``RequestOutput`` objects to UTF-8 JSON bytes for host broadcast."""
    records: list[dict[str, tp.Any]] = []
    for out in outputs:
        comps: list[dict[str, tp.Any]] = []
        for comp in getattr(out, "outputs", None) or ():
            raw_lps = getattr(comp, "logprobs", None)
            ser_lps: list[tp.Any] | None = None
            if raw_lps is not None:
                ser_lps = []
                for entry in raw_lps:
                    if isinstance(entry, collections.abc.Mapping):
                        entry_map: dict[str, tp.Any] = {}
                        for k, v in entry.items():
                            lp_val = getattr(v, "logprob", v)
                            try:
                                entry_map[str(k)] = float(lp_val)
                            except (TypeError, ValueError):
                                entry_map[str(k)] = _to_jsonable(lp_val)
                        ser_lps.append(entry_map)
                    elif entry is None:
                        ser_lps.append(None)
                    else:
                        lp_val = getattr(entry, "logprob", entry)
                        try:
                            ser_lps.append(float(lp_val))
                        except (TypeError, ValueError):
                            ser_lps.append(_to_jsonable(lp_val))
            raw_wvs = getattr(comp, "weight_version_segments", None)
            ser_wvs = [[int(start), int(ver)] for start, ver in raw_wvs] if raw_wvs is not None else None
            raw_okv = getattr(comp, "oldest_kv_weight_version", None)
            ser_okv = int(raw_okv) if raw_okv is not None else None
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
                    "weight_version_segments": ser_wvs,
                    "oldest_kv_weight_version": ser_okv,
                }
            )
        raw_prompt = getattr(out, "prompt", None)
        if raw_prompt is None:
            prompt_payload: tp.Any = None
        elif isinstance(raw_prompt, (list, tuple)):
            if all(p is None or isinstance(p, str) for p in raw_prompt):
                prompt_payload = "".join(p for p in raw_prompt if p is not None)
            else:
                prompt_payload = _to_jsonable(list(raw_prompt))
        elif isinstance(raw_prompt, dict):
            prompt_payload = _to_jsonable(raw_prompt)
        else:
            prompt_payload = str(raw_prompt)
        records.append(
            {
                "request_id": str(getattr(out, "request_id", "") or ""),
                "prompt": prompt_payload,
                "prompt_token_ids": esurge_generation._flatten_prompt_token_ids(getattr(out, "prompt_token_ids", None)),
                "finished": bool(getattr(out, "finished", True)),
                "outputs": comps,
            }
        )
    return json.dumps(records, ensure_ascii=False, default=_to_jsonable).encode("utf-8")


def deserialize_request_outputs(payload: bytes) -> list[tp.Any]:
    """Reconstruct eSurge ``RequestOutput`` objects serialized by :func:`serialize_request_outputs`."""
    from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput

    records = json.loads(payload.decode("utf-8")) if payload else []
    restored: list[RequestOutput] = []
    for rec in records:
        comps: list[CompletionOutput] = []
        for c in rec.get("outputs") or ():
            raw_lps = c.get("logprobs")
            lps = None
            if raw_lps is not None:
                lps = []
                for entry in raw_lps:
                    if isinstance(entry, dict):
                        restored_map: dict[tp.Any, tp.Any] = {}
                        for k, v in entry.items():
                            try:
                                key: tp.Any = int(k)
                            except (TypeError, ValueError):
                                key = k
                            restored_map[key] = float(v) if isinstance(v, (int, float)) else v
                        lps.append(restored_map)
                    else:
                        lps.append(entry)
            raw_wvs = c.get("weight_version_segments")
            wvs = [(int(start), int(ver)) for start, ver in raw_wvs] if raw_wvs is not None else None
            raw_okv = c.get("oldest_kv_weight_version")
            okv = int(raw_okv) if raw_okv is not None else None
            comp = CompletionOutput(
                index=int(c.get("index", 0)),
                text=str(c.get("text", "")),
                token_ids=[int(t) for t in (c.get("token_ids") or ())],
                logprobs=lps,
                finish_reason=c.get("finish_reason"),
                weight_version_segments=wvs,
                oldest_kv_weight_version=okv,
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
                prompt=rec.get("prompt"),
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
    """Run a batch of prompts concurrently through ``session`` with optional heterogeneous ``SamplingParams``.

    Preserves exact input prompt ordering while honoring ``session.turn_timeout_seconds`` and
    ``session.straggler_cutoff_ratio`` / ``session.straggler_grace_seconds``.
    """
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
        p_ids = prompt_token_ids[idx] if prompt_token_ids is not None else None
        out = session.generate_request_output(
            prompts[idx],
            prompt_token_ids=p_ids,
            sampling_params=sp,
            use_tqdm=use_tqdm and n_prompts == 1,
        )
        with done_lock:
            completed += 1
            cur_done = completed
        session.arm_straggler_cutoff(
            cur_done,
            n_prompts,
            unfinished_count_fn=lambda: max(0, n_prompts - completed),
        )
        return idx, out

    workers = max(1, min(int(max_workers or n_prompts), n_prompts))
    if workers == 1:
        for idx in range(n_prompts):
            _, results[idx] = _run_one(idx)
        return results

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, idx) for idx in range(n_prompts)]
        try:
            for fut in concurrent.futures.as_completed(futs):
                idx, out = fut.result()
                results[idx] = out
        except BaseException:
            session.trigger_cutoff("worker_error")
            raise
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

    gw_indices = [i for i, flag in enumerate(is_gateway_flags) if flag]
    step_indices = [i for i, flag in enumerate(is_gateway_flags) if not flag]

    if not step_indices:
        return gateway_runner(gw_indices, [items[i] for i in gw_indices])
    if not gw_indices:
        return step_runner(step_indices, [items[i] for i in step_indices])

    gw_results = gateway_runner(gw_indices, [items[i] for i in gw_indices])
    step_results = step_runner(step_indices, [items[i] for i in step_indices])
    merged: list[_ResT] = [None] * n_items  # type: ignore[list-item]
    for orig_idx, res in zip(gw_indices, gw_results, strict=True):
        merged[orig_idx] = res
    for orig_idx, res in zip(step_indices, step_results, strict=True):
        merged[orig_idx] = res
    return merged
