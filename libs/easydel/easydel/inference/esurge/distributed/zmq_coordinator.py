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

"""ZeroMQ ROUTER/DEALER step-coordination plane for multi-host lockstep eSurge execution."""

from __future__ import annotations

import hmac
import threading
import time
import traceback
import typing

from ..logger import logger
from . import wire
from ._zmq import (
    InprocWakeOutbox,
    close_sockets,
    configure_zmq_socket,
    decode_wire_frame,
    dial_dealer_hello,
    flush_and_heartbeat,
    open_poller,
    send_wire,
)
from .coordinator import StepCoordinationError, StepHandle, format_tcp_endpoint
from .protocol import compute_sampled_digest

if typing.TYPE_CHECKING:
    from ..outputs import ModelRunnerOutput
    from ..scheduler.output import SchedulerOutput

_POLL_MS = 50
_DEST_WORKERS = object()
_DEST_ALL = object()
_WORKER_EXEC_ERR = "worker ranks execute the leader's step stream, not their own."


def _worker_identity(rank: int) -> bytes:
    return f"rank-{rank}".encode()


class _StepLedger:
    """Leader-side record of expected worker acks, step deadlines, digests, and heartbeats."""

    def __init__(self, worker_ranks: list[int], *, step_timeout_s: float, heartbeat_timeout_s: float) -> None:
        self.cond = threading.Condition()
        self.step_timeout_s, self.heartbeat_timeout_s = float(step_timeout_s), float(heartbeat_timeout_s)
        self.last_acked: dict[int, int] = {r: 0 for r in worker_ranks}
        self.deadlines: dict[tuple[int, int], float] = {}
        self.last_heartbeat: dict[int, float] = {r: time.monotonic() for r in worker_ranks}
        self.failure: str | None = None
        self.pending_checks: dict[int, dict] = {}

    def expect(self, step_id: int, ranks: typing.Iterable[int]) -> None:
        with self.cond:
            deadline = time.monotonic() + self.step_timeout_s
            for rank in ranks:
                self.deadlines[(step_id, rank)] = deadline

    def record_leader_result(self, step_id: int, num_reqs: int, digest: str | None) -> None:
        with self.cond:
            self.pending_checks.setdefault(step_id, {"leader": None, "workers": {}})["leader"] = (num_reqs, digest)
            self._compare_locked(step_id)

    def record_ack(self, ack: wire.StepAck) -> None:
        with self.cond:
            self.deadlines.pop((ack.step_id, ack.rank), None)
            self.last_heartbeat[ack.rank] = time.monotonic()
            if not ack.ok:
                self.failure = f"worker rank={ack.rank} failed step {ack.step_id}: {ack.error}\n{ack.traceback or ''}"
                self.cond.notify_all()
                return
            self.last_acked[ack.rank] = max(self.last_acked.get(ack.rank, 0), ack.step_id)
            if ack.num_reqs >= 0 or ack.digest is not None:
                self.pending_checks.setdefault(ack.step_id, {"leader": None, "workers": {}})["workers"][ack.rank] = (
                    ack.num_reqs,
                    ack.digest,
                )
                self._compare_locked(ack.step_id)
            self.cond.notify_all()

    def _compare_locked(self, step_id: int) -> None:
        entry = self.pending_checks.get(step_id)
        if entry is None or entry["leader"] is None:
            return
        leader_num, leader_digest = entry["leader"]
        for rank, (num_reqs, digest) in list(entry["workers"].items()):
            if num_reqs >= 0 and leader_num >= 0 and num_reqs != leader_num:
                self.failure = f"lockstep divergence at step {step_id}: leader num_reqs={leader_num}, worker rank={rank} num_reqs={num_reqs}"
            if digest is not None and leader_digest is not None and digest != leader_digest:
                self.failure = f"sampled-token digest mismatch at step {step_id}: leader={leader_digest}, worker rank={rank} digest={digest}"
        if all(r in entry["workers"] for r in self.last_acked):
            self.pending_checks.pop(step_id, None)

    def record_heartbeat(self, rank: int) -> None:
        with self.cond:
            self.last_heartbeat[rank] = time.monotonic()

    def min_acked(self) -> int:
        with self.cond:
            return min(self.last_acked.values()) if self.last_acked else 0

    def wait_for_window(self, step_id: int, max_inflight: int) -> None:
        deadline = time.monotonic() + self.step_timeout_s
        with self.cond:
            while self.failure is None:
                lowest = min(self.last_acked.values()) if self.last_acked else step_id
                if step_id - lowest <= max_inflight:
                    return
                if (remaining := deadline - time.monotonic()) <= 0:
                    self.failure = (
                        f"flow-control window stalled before step {step_id}: slowest worker acked {lowest}, "
                        f"window={max_inflight}, timeout={self.step_timeout_s}s"
                    )
                    break
                self.cond.wait(timeout=min(remaining, 0.25))
            raise StepCoordinationError(self.failure)

    def sweep(self) -> None:
        now = time.monotonic()
        with self.cond:
            if self.failure is not None:
                return
            for (step_id, rank), deadline in list(self.deadlines.items()):
                if now > deadline:
                    self.failure = f"worker rank={rank} missed the ack deadline for step {step_id} ({self.step_timeout_s}s); assuming it is wedged or dead"
                    self.cond.notify_all()
                    return
            busy = {rank for _, rank in self.deadlines}
            for rank, beat in self.last_heartbeat.items():
                if rank not in busy and now - beat > self.heartbeat_timeout_s:
                    self.failure = f"worker rank={rank} stopped heartbeating ({self.heartbeat_timeout_s}s); assuming the process died"
                    self.cond.notify_all()
                    return

    def raise_if_failed(self) -> None:
        with self.cond:
            if self.failure is not None:
                raise StepCoordinationError(self.failure)


class ZmqLeaderCoordinator:
    """Leader-side ZMQ coordinator replicating the step stream and serving request-plane clients."""

    is_leader, rank = True, 0

    def __init__(
        self,
        runner,
        *,
        world_size: int,
        bind_host: str = "0.0.0.0",
        control_port: int = 19666,
        auth_token: str,
        config_fingerprint: str,
        ready_timeout_s: float = 600.0,
        step_timeout_s: float = 30.0,
        heartbeat_interval_s: float = 1.0,
        heartbeat_timeout_s: float = 5.0,
        verify_digest_interval: int = 64,
        max_inflight_steps: int = 4,
        engine_spec: wire.EngineSpec | None = None,
        plane_handler: typing.Callable[[bytes, wire.WireMessage, bytes | None], None] | None = None,
    ) -> None:
        self._runner, self.world_size = runner, int(world_size)
        self._bind_endpoint = format_tcp_endpoint(bind_host, int(control_port))
        self._auth_token, self._config_fingerprint = str(auth_token), str(config_fingerprint)
        self._ready_timeout_s, self._step_timeout_s = float(ready_timeout_s), float(step_timeout_s)
        self._heartbeat_interval_s, self._heartbeat_timeout_s = float(heartbeat_interval_s), float(heartbeat_timeout_s)
        self._verify_digest_interval, self._max_inflight = int(verify_digest_interval), max(1, int(max_inflight_steps))
        self._engine_spec, self._plane_handler = engine_spec, plane_handler
        self._client_evict_handler: typing.Callable[[bytes], None] | None = None
        self._stats_provider: typing.Callable[[], wire.QueueStats] | None = None
        self._wake = InprocWakeOutbox("leader")
        self._io_thread: threading.Thread | None = None
        self._stop_io = threading.Event()
        self._reset_control_state()

    @property
    def supports_overlap(self) -> bool:
        return self.world_size <= 1 or self._max_inflight >= 2

    def _reset_control_state(self) -> None:
        self._ledger = _StepLedger(
            list(range(1, self.world_size)),
            step_timeout_s=self._step_timeout_s,
            heartbeat_timeout_s=self._heartbeat_timeout_s,
        )
        self._next_step_id = 0
        self._undrained_async: set[int] = set()
        self._helloed: set[int] = set()
        self._ready: set[int] = set()
        self._bound_event, self._ready_event = threading.Event(), threading.Event()
        self._bind_error: BaseException | None = None
        self._hello_error: str | None = None
        self._client_identities: dict[str, bytes] = {}
        self._stop_io.clear()
        self._wake.clear()

    def _fail_start(self, reason: str, msg: str, cause: BaseException | None = None) -> typing.NoReturn:
        self.shutdown(reason)
        raise StepCoordinationError(msg) from cause

    def start(self) -> None:
        """Bind the ROUTER socket and block until every worker has helloed and readied."""
        if self._io_thread is not None and self._io_thread.is_alive():
            return
        self._io_thread = None
        self._reset_control_state()
        self._io_thread = threading.Thread(target=self._io_loop, name="eSurgeCoordLeaderIO", daemon=True)
        self._io_thread.start()
        if not self._bound_event.wait(self._ready_timeout_s):
            self._fail_start(
                "bind timeout",
                f"timed out after {self._ready_timeout_s}s binding control plane at {self._bind_endpoint}",
            )
        if self._bind_error is not None:
            self._fail_start(
                "bind failed",
                f"failed to bind control plane at {self._bind_endpoint}: {self._bind_error}",
                self._bind_error,
            )
        if not self._ready_event.wait(self._ready_timeout_s):
            self._fail_start(
                "ready timeout",
                f"timed out after {self._ready_timeout_s}s waiting for {self.world_size - 1} worker(s); "
                f"helloed={sorted(self._helloed)}, ready={sorted(self._ready)}",
            )
        if self._hello_error is not None:
            self._fail_start("handshake error", self._hello_error)
        logger.info("eSurge coordinator: %d worker(s) ready.", self.world_size - 1)

    def set_plane_handler(self, handler: typing.Callable[[bytes, wire.WireMessage, bytes | None], None] | None) -> None:
        self._plane_handler = handler

    def set_client_evict_handler(self, handler: typing.Callable[[bytes], None] | None) -> None:
        self._client_evict_handler = handler

    def set_stats_provider(self, provider: typing.Callable[[], wire.QueueStats] | None) -> None:
        self._stats_provider = provider

    def _notify_client_evicted(self, identity: bytes) -> None:
        if self._client_evict_handler is not None:
            try:
                self._client_evict_handler(identity)
            except Exception:
                logger.exception("eSurge coordinator: client-evict handler failed for %r", identity)

    def send_to_peer(self, identity: bytes, header: wire.WireMessage, payload: bytes | None = None) -> None:
        self._wake.put((identity, wire.encode_message(header), payload))

    def client_identity(self, client_id: str) -> bytes | None:
        return self._client_identities.get(client_id)

    def _want_digest(self, step_id: int) -> bool:
        return self._verify_digest_interval > 0 and step_id % self._verify_digest_interval == 0

    def _broadcast_step(self, step_id: int, mode: int, scheduler_output, want_digest: bool) -> None:
        if self.world_size <= 1:
            return
        self._ledger.raise_if_failed()
        if len(self._undrained_async) >= self._max_inflight:
            raise StepCoordinationError(
                f"cannot dispatch step {step_id}: {len(self._undrained_async)} undrained async step(s) "
                f"already fill max_inflight_steps={self._max_inflight}; workers cannot ack async steps "
                "until Drain is sent (set distributed_max_inflight_steps >= 2 for overlap execution)"
            )
        self._ledger.wait_for_window(step_id, self._max_inflight)
        self._ledger.expect(step_id, self._ledger.last_acked.keys())
        self._wake.put(
            (
                _DEST_WORKERS,
                wire.encode_message(wire.Step(step_id=step_id, mode=mode, want_digest=want_digest)),
                wire.encode_payload(scheduler_output),
            )
        )

    def execute_sync(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """Broadcast ``Step(SYNC)`` to workers and execute synchronously on the local runner."""
        step_id = self._next_step_id + 1
        want_digest = self._want_digest(step_id)
        self._broadcast_step(step_id, wire.STEP_MODE_SYNC, scheduler_output, want_digest)
        self._next_step_id = step_id
        model_output = self._runner.execute_model(scheduler_output)
        self._record_local(step_id, model_output, want_digest)
        return model_output

    def execute_async(self, scheduler_output: SchedulerOutput) -> StepHandle:
        """Broadcast ``Step(ASYNC)`` to workers and dispatch asynchronously on the local runner."""
        step_id = self._next_step_id + 1
        self._broadcast_step(step_id, wire.STEP_MODE_ASYNC, scheduler_output, want_digest=False)
        self._next_step_id = step_id
        if self.world_size > 1:
            self._undrained_async.add(step_id)
        return StepHandle(step_id, self._runner.execute_model_async(scheduler_output), scheduler_output)

    def drain(self, handle: StepHandle) -> ModelRunnerOutput:
        """Broadcast ``Drain`` to workers and wait for the local runner handle."""
        want_digest = False
        if self.world_size > 1:
            self._ledger.raise_if_failed()
            self._undrained_async.discard(handle.step_id)
            want_digest = self._want_digest(handle.step_id)
            self._ledger.expect(handle.step_id, self._ledger.last_acked.keys())
            self._wake.put(
                (_DEST_WORKERS, wire.encode_message(wire.Drain(step_id=handle.step_id, want_digest=want_digest)), None)
            )
        model_output = self._runner.wait_for_execution(handle.runner_handle)
        self._record_local(handle.step_id, model_output, want_digest)
        return model_output

    def _record_local(self, step_id: int, model_output, want_digest: bool) -> None:
        if self.world_size <= 1:
            return
        num_reqs = len(getattr(model_output, "req_ids", []) or [])
        digest = compute_sampled_digest(model_output.req_ids, model_output.sampled_token_ids) if want_digest else None
        self._ledger.record_leader_result(step_id, num_reqs, digest)

    def check_health(self) -> None:
        self._ledger.raise_if_failed()

    def run_worker_loop(self, stop_event) -> None:
        raise StepCoordinationError("run_worker_loop called on the leader coordinator.")

    def shutdown(self, reason: str = "") -> None:
        """Broadcast ``Shutdown``, stop the IO thread, and close control-plane sockets."""
        thread = self._io_thread
        if thread is None:
            return
        if thread.is_alive():
            self._wake.put((_DEST_ALL, wire.encode_message(wire.Shutdown(reason=reason)), None))
            time.sleep(0.05)
            self._stop_io.set()
            self._wake.poke()
            thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning("eSurge coordinator: leader IO thread did not exit within 5.0s")
            return
        if self._io_thread is thread:
            self._io_thread = None

    def _handle_hello(
        self,
        sock,
        identity: bytes,
        message: wire.Hello,
        worker_identities: dict[int, bytes],
        worker_authed: dict[bytes, int],
        client_authed: dict[bytes, str],
        client_last_seen: dict[bytes, float],
    ) -> None:
        if not hmac.compare_digest(str(message.auth), self._auth_token):
            logger.warning("eSurge coordinator: rejecting peer with bad auth token")
            return
        if message.role == wire.ROLE_CLIENT:
            client_id = str(message.client_id or "").strip()
            if not client_id:
                logger.warning("eSurge coordinator: rejecting ROLE_CLIENT peer with empty client_id")
                return
            if self._ledger.failure is not None:
                send_wire(
                    sock,
                    wire.encode_message(wire.Shutdown(reason=f"engine world failed: {self._ledger.failure}")),
                    identity=identity,
                )
                return
            if (prev := self._client_identities.get(client_id)) is not None and prev != identity:
                client_authed.pop(prev, None)
                client_last_seen.pop(prev, None)
                self._notify_client_evicted(prev)
            self._client_identities[client_id], client_authed[identity], client_last_seen[identity] = (
                identity,
                client_id,
                time.monotonic(),
            )
            send_wire(sock, wire.encode_message(wire.HelloOk(rank=-1, engine_spec=self._engine_spec)), identity=identity)
            return
        if message.role != wire.ROLE_WORKER:
            logger.warning("eSurge coordinator: rejecting peer with unknown role %r", message.role)
            return
        if message.world_size != self.world_size:
            self._hello_error = (
                f"worker rank={message.rank} reports world_size={message.world_size}, leader expects {self.world_size}"
            )
            self._ready_event.set()
            return
        if not (1 <= message.rank < self.world_size):
            logger.warning(
                "eSurge coordinator: rejecting worker Hello with invalid rank=%r for world_size=%d",
                message.rank,
                self.world_size,
            )
            return
        if message.config_fingerprint != self._config_fingerprint:
            self._hello_error = (
                f"worker rank={message.rank} config mismatch: {message.config_fingerprint} != {self._config_fingerprint}"
            )
            self._ready_event.set()
            return
        if (prev_worker := worker_identities.get(message.rank)) is not None and prev_worker != identity:
            worker_authed.pop(prev_worker, None)
        worker_identities[message.rank], worker_authed[identity] = identity, message.rank
        self._helloed.add(message.rank)
        send_wire(
            sock, wire.encode_message(wire.HelloOk(rank=message.rank, engine_spec=self._engine_spec)), identity=identity
        )

    def _io_loop(self) -> None:
        import zmq

        ctx = zmq.Context.instance()
        sock = wake_pull = wake_push = None
        try:
            sock = ctx.socket(zmq.ROUTER)
            configure_zmq_socket(sock, zmq)
            sock.bind(self._bind_endpoint)
            poller, wake_pull, wake_push = open_poller(ctx, zmq, sock, self._wake)
        except BaseException as exc:
            self._bind_error = exc
            self._wake.close(wake_pull, wake_push)
            close_sockets((sock, 0))
            self._bound_event.set()
            self._ready_event.set()
            return

        self._bound_event.set()
        if self.world_size <= 1:
            self._ready_event.set()
        worker_identities: dict[int, bytes] = {}
        worker_authed: dict[bytes, int] = {}
        client_authed: dict[bytes, str] = {}
        client_last_seen: dict[bytes, float] = {}
        expected_ranks = set(range(1, self.world_size))
        last_beat = last_sweep = 0.0
        failure_announced = False

        def _send_many(identities, header: bytes, payload: bytes | None = None) -> None:
            for ident in identities:
                send_wire(sock, header, payload, identity=ident)

        def _drain_outbox() -> None:
            for dest, header, payload in self._wake.drain_items():
                if dest is _DEST_WORKERS or dest is _DEST_ALL:
                    _send_many(worker_identities.values(), header, payload)
                    if dest is _DEST_ALL:
                        _send_many(self._client_identities.values(), header, payload)
                else:
                    send_wire(sock, header, payload, identity=dest)

        def _valid_worker(ident: bytes, worker_rank: int | None, msg_rank: int, label: str) -> bool:
            if worker_rank is None or msg_rank != worker_rank or worker_identities.get(worker_rank) != ident:
                logger.warning("eSurge coordinator: rejecting forged %s(rank=%r) from %r", label, msg_rank, ident)
                return False
            return True

        try:
            while not self._stop_io.is_set():
                _drain_outbox()
                now = time.monotonic()
                if now - last_beat >= self._heartbeat_interval_s and (worker_identities or self._client_identities):
                    beat = wire.encode_message(wire.Heartbeat(rank=0, ts=time.time()))
                    _send_many(worker_identities.values(), beat)
                    stats_frame = None
                    if self._client_identities and self._stats_provider is not None:
                        try:
                            stats_frame = wire.encode_message(self._stats_provider())
                        except Exception:
                            logger.debug("eSurge coordinator: stats provider failed", exc_info=True)
                    _send_many(self._client_identities.values(), beat)
                    if stats_frame is not None:
                        _send_many(self._client_identities.values(), stats_frame)
                    last_beat = now

                if now - last_sweep >= 0.5:
                    for ident, seen_at in list(client_last_seen.items()):
                        if now - seen_at > self._heartbeat_timeout_s:
                            client_last_seen.pop(ident, None)
                            cid = client_authed.pop(ident, None)
                            if cid is not None and self._client_identities.get(cid) == ident:
                                self._client_identities.pop(cid, None)
                            self._notify_client_evicted(ident)
                            logger.info("eSurge coordinator: evicted silent request-plane client %r", cid)
                    if self._ready_event.is_set():
                        self._ledger.sweep()
                        if (
                            (failure := self._ledger.failure) is not None
                            and not failure_announced
                            and self._client_identities
                        ):
                            _send_many(
                                self._client_identities.values(),
                                wire.encode_message(wire.Shutdown(reason=f"engine world failed: {failure}")),
                            )
                            failure_announced = True
                            logger.error("eSurge coordinator: told request-plane clients the world failed: %s", failure)
                    last_sweep = now

                events = dict(poller.poll(_POLL_MS))
                if wake_pull in events:
                    self._wake.drain_wake(wake_pull)
                if sock not in events:
                    continue
                frames = sock.recv_multipart()
                if (decoded := decode_wire_frame(frames, 1, label="eSurge coordinator")) is None:
                    continue
                identity, (message, payload) = frames[0], decoded
                if isinstance(message, wire.Hello):
                    self._handle_hello(
                        sock, identity, message, worker_identities, worker_authed, client_authed, client_last_seen
                    )
                    continue
                worker_rank, is_client = worker_authed.get(identity), identity in client_authed
                if worker_rank is None and not is_client:
                    logger.warning("eSurge coordinator: dropping frame from unauthenticated peer")
                    continue
                if isinstance(message, wire.Ready):
                    if _valid_worker(identity, worker_rank, message.rank, "Ready"):
                        assert worker_rank is not None
                        self._ready.add(worker_rank)
                        self._ledger.record_heartbeat(worker_rank)
                        if self._ready == expected_ranks:
                            self._ready_event.set()
                elif isinstance(message, wire.StepAck):
                    if _valid_worker(identity, worker_rank, message.rank, "StepAck"):
                        self._ledger.record_ack(message)
                elif isinstance(message, wire.Heartbeat):
                    if worker_rank is not None:
                        if _valid_worker(identity, worker_rank, message.rank, "worker Heartbeat"):
                            self._ledger.record_heartbeat(worker_rank)
                    elif is_client:
                        client_last_seen[identity] = time.monotonic()
                elif self._plane_handler is not None:
                    if is_client:
                        client_last_seen[identity] = time.monotonic()
                    try:
                        self._plane_handler(identity, message, payload)
                    except Exception:
                        logger.exception("eSurge coordinator: plane handler failed")
        finally:
            try:
                _drain_outbox()
            except Exception:
                logger.debug("eSurge coordinator: final outbox drain failed during shutdown", exc_info=True)
            self._wake.close(wake_pull, wake_push)
            close_sockets((sock, 500))


class ZmqWorkerCoordinator:
    """Worker-side ZMQ coordinator replaying the leader's step stream in exact FIFO order."""

    supports_overlap, is_leader = True, False

    def __init__(
        self,
        runner,
        *,
        rank: int,
        world_size: int,
        leader_addr: str,
        control_port: int = 19666,
        auth_token: str,
        config_fingerprint: str,
        connect_timeout_s: float = 15.0,
        heartbeat_interval_s: float = 1.0,
        heartbeat_timeout_s: float = 5.0,
    ) -> None:
        self._runner, self.rank, self.world_size = runner, int(rank), int(world_size)
        self._endpoint = format_tcp_endpoint(leader_addr, int(control_port))
        self._auth_token, self._config_fingerprint = str(auth_token), str(config_fingerprint)
        self._connect_timeout_s, self._heartbeat_interval_s, self._heartbeat_timeout_s = (
            float(connect_timeout_s),
            float(heartbeat_interval_s),
            float(heartbeat_timeout_s),
        )
        self._sock = self._ctx = self.engine_spec = self._plane_handler = None
        self._wake = InprocWakeOutbox("worker")
        self._worker_outbox = self._wake.queue

    def set_plane_handler(self, handler: typing.Callable[[wire.WireMessage, bytes | None], None] | None) -> None:
        self._plane_handler = handler

    def send_to_leader(self, header: wire.WireMessage, payload: bytes | None = None) -> None:
        self._wake.put((wire.encode_message(header), payload))

    def start(self) -> None:
        """Connect to the leader, perform the ``Hello``/``HelloOk`` handshake, and save ``engine_spec``."""
        import zmq

        if self._sock is not None:
            self.shutdown()
        self._wake.clear()
        self._ctx = zmq.Context.instance()
        hello = wire.Hello(
            rank=self.rank,
            world_size=self.world_size,
            config_fingerprint=self._config_fingerprint,
            auth=self._auth_token,
        )
        try:
            sock, reply = dial_dealer_hello(
                self._ctx,
                zmq,
                endpoint=self._endpoint,
                identity=_worker_identity(self.rank),
                hello=hello,
                timeout_s=self._connect_timeout_s,
                timeout_exc=StepCoordinationError,
                error_exc=StepCoordinationError,
                label=f"worker rank={self.rank}",
            )
        except BaseException:
            self._sock = None
            raise
        self.engine_spec, self._sock = reply.engine_spec, sock

    def execute_sync(self, scheduler_output):
        raise StepCoordinationError(_WORKER_EXEC_ERR)

    def execute_async(self, scheduler_output):
        raise StepCoordinationError(_WORKER_EXEC_ERR)

    def drain(self, handle):
        raise StepCoordinationError(_WORKER_EXEC_ERR)

    def check_health(self) -> None: ...

    def _send_ack(
        self,
        sock,
        step_id: int,
        phase: int,
        *,
        model_output=None,
        want_digest: bool = False,
        exc: BaseException | None = None,
    ) -> None:
        if exc is not None:
            ack = wire.StepAck(
                rank=self.rank, step_id=step_id, phase=phase, ok=False, error=str(exc), traceback=traceback.format_exc()
            )
        else:
            digest = (
                compute_sampled_digest(model_output.req_ids, model_output.sampled_token_ids) if want_digest else None
            )
            ack = wire.StepAck(
                rank=self.rank,
                step_id=step_id,
                phase=phase,
                ok=True,
                num_reqs=len(getattr(model_output, "req_ids", []) or []),
                digest=digest,
            )
        send_wire(sock, wire.encode_message(ack))

    def run_worker_loop(self, stop_event) -> None:
        """Block replaying ``Step``/``Drain`` commands until ``Shutdown``, ``stop_event``, or error."""
        import zmq

        if self._sock is None:
            raise StepCoordinationError("run_worker_loop called before start().")
        sock, wake_pull, wake_push = self._sock, None, None
        try:
            poller, wake_pull, wake_push = open_poller(self._ctx, zmq, sock, self._wake)
            send_wire(sock, wire.encode_message(wire.Ready(rank=self.rank)))
            inflight: dict[int, typing.Any] = {}
            last_leader_beat, last_beat_sent = time.monotonic(), 0.0
            logger.info("eSurge worker rank=%d: replaying the leader step stream.", self.rank)
            while not stop_event.is_set():
                last_beat_sent = flush_and_heartbeat(
                    sock,
                    self._wake,
                    rank=self.rank,
                    hb_interval_s=self._heartbeat_interval_s,
                    last_beat_sent=last_beat_sent,
                )
                if time.monotonic() - last_leader_beat > self._heartbeat_timeout_s and not sock.poll(0):
                    raise StepCoordinationError(
                        f"worker rank={self.rank}: leader silent for more than {self._heartbeat_timeout_s}s; assuming it died"
                    )
                events = dict(poller.poll(_POLL_MS))
                if wake_pull in events:
                    self._wake.drain_wake(wake_pull)
                if sock not in events:
                    continue
                if (
                    decoded := decode_wire_frame(sock.recv_multipart(), 0, label=f"eSurge worker rank={self.rank}")
                ) is None:
                    continue
                message, payload = decoded
                if isinstance(message, wire.Heartbeat):
                    last_leader_beat = time.monotonic()
                    continue
                if isinstance(message, wire.Shutdown):
                    logger.info("eSurge worker rank=%d: leader shutdown (%s).", self.rank, message.reason)
                    return
                if isinstance(message, (wire.Step, wire.Drain)):
                    last_leader_beat = time.monotonic()
                    phase = wire.ACK_PHASE_SYNC_DONE if isinstance(message, wire.Step) else wire.ACK_PHASE_DRAINED
                    try:
                        model_out = None
                        if isinstance(message, wire.Step):
                            if payload is None:
                                raise StepCoordinationError(
                                    f"worker rank={self.rank}: Step {message.step_id} missing payload frame"
                                )
                            sched_out = wire.decode_payload(payload)
                            if message.mode == wire.STEP_MODE_ASYNC:
                                inflight[message.step_id] = self._runner.execute_model_async(sched_out)
                            else:
                                model_out = self._runner.execute_model(sched_out)
                        else:
                            if (handle := inflight.pop(message.step_id, None)) is None:
                                raise StepCoordinationError(f"drain for unknown step {message.step_id}")
                            model_out = self._runner.wait_for_execution(handle)
                        if model_out is not None:
                            self._send_ack(
                                sock, message.step_id, phase, model_output=model_out, want_digest=message.want_digest
                            )
                    except Exception as exc:
                        self._send_ack(sock, message.step_id, phase, exc=exc)
                        raise
                    last_leader_beat = time.monotonic()
                    continue
                if self._plane_handler is not None:
                    last_leader_beat = time.monotonic()
                    try:
                        self._plane_handler(message, payload)
                    except Exception:
                        logger.exception("eSurge worker rank=%d: plane handler failed", self.rank)
            logger.info("eSurge worker rank=%d: stop requested.", self.rank)
        finally:
            self._wake.close(wake_pull, wake_push)

    def shutdown(self, reason: str = "") -> None:
        close_sockets((self._sock, 500))
        self._sock = None
