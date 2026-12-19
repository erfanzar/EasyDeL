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
"""Versioned learner-to-sampler weight transport for disaggregated asynchronous RL."""

from __future__ import annotations

import base64
import collections
import contextlib
import dataclasses
import enum
import itertools
import json
import logging
import math
import selectors
import socket
import struct
import threading
import time
import types
import typing as tp

logger = logging.getLogger(__name__)

__all__ = (
    "InProcessWeightTransport",
    "JaxTransferClient",
    "JaxTransferServerBackend",
    "LeafSpec",
    "OfferOutcome",
    "RemoteSubscriberBridge",
    "RemoteWeightSubscriber",
    "SocketMessageChannel",
    "WeightOffer",
    "WeightOfferSettled",
    "WeightPublisher",
    "WeightSubscriber",
    "WeightTransferStalled",
    "WeightTransportBackend",
    "WeightTransportClosed",
    "WeightTransportError",
    "WeightVersionChainError",
    "verify_offer_chain",
)


class WeightTransportError(RuntimeError):
    """Base class for weight-transport failures."""


class WeightTransportClosed(WeightTransportError):
    """The publisher, subscriber or channel was closed."""


class WeightVersionChainError(WeightTransportError):
    """An offer does not extend the version the subscriber has installed."""


class WeightTransferStalled(WeightTransportError):
    """A pull did not settle within the configured ``pull_timeout``."""


class OfferOutcome(enum.StrEnum):
    """Final settlement of a :class:`WeightOffer`."""

    ACKED = "acked"
    DECLINED = "declined"
    SUPERSEDED = "superseded"
    STALLED = "stalled"
    CLOSED = "closed"


class WeightOfferSettled(WeightTransportError):
    """An operation targeted an offer that has already been settled."""

    def __init__(self, message: str, outcome: OfferOutcome | None = None):
        super().__init__(message)
        self.outcome = outcome


@dataclasses.dataclass(frozen=True, slots=True)
class WeightOffer:
    """One offer of a staged snapshot to one subscriber."""

    offer_id: int
    subscriber: str
    version: int
    predecessor: int | None
    descriptor: tp.Mapping[str, tp.Any] = dataclasses.field(default_factory=dict)
    metadata: tp.Mapping[str, tp.Any] = dataclasses.field(default_factory=dict)

    @property
    def skipped_versions(self) -> int:
        return 0 if self.predecessor is None else self.version - self.predecessor - 1

    def to_wire(self) -> dict[str, tp.Any]:
        return {
            "offer_id": self.offer_id,
            "subscriber": self.subscriber,
            "version": self.version,
            "predecessor": self.predecessor,
            "descriptor": dict(self.descriptor),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_wire(cls, data: tp.Mapping[str, tp.Any]) -> WeightOffer:
        return cls(
            offer_id=int(data["offer_id"]),
            subscriber=str(data["subscriber"]),
            version=int(data["version"]),
            predecessor=None if data["predecessor"] is None else int(data["predecessor"]),
            descriptor=types.MappingProxyType(dict(data.get("descriptor") or {})),
            metadata=types.MappingProxyType(dict(data.get("metadata") or {})),
        )


def verify_offer_chain(offer: WeightOffer, installed_version: int | None) -> None:
    """Verify ``offer`` extends ``installed_version`` strictly forward."""
    if offer.predecessor != installed_version:
        raise WeightVersionChainError(
            f"offer {offer.offer_id} for version {offer.version} names predecessor {offer.predecessor}, "
            f"but subscriber {offer.subscriber!r} has version {installed_version} installed"
        )
    if installed_version is not None and offer.version <= installed_version:
        raise WeightVersionChainError(
            f"offer {offer.offer_id} does not advance subscriber {offer.subscriber!r}: "
            f"offered version {offer.version} <= installed version {installed_version}"
        )


class WeightTransportBackend(tp.Protocol):
    """Publisher-side staging backend."""

    def stage(self, version: int, snapshot: tp.Any) -> tp.Any: ...
    def describe(self, handle: tp.Any) -> tp.Mapping[str, tp.Any]: ...
    def serve(self, handle: tp.Any, offer_id: int, timeout: float | None) -> None: ...
    def release(self, handle: tp.Any) -> None: ...


class InProcessWeightTransport:
    """Zero-copy backend for samplers living in the learner process."""

    def stage(self, version: int, snapshot: tp.Any) -> tp.Any:
        del version
        return snapshot

    def describe(self, handle: tp.Any) -> tp.Mapping[str, tp.Any]:
        del handle
        return {"kind": "in_process"}

    def serve(self, handle: tp.Any, offer_id: int, timeout: float | None) -> None:
        del handle, offer_id, timeout

    def release(self, handle: tp.Any) -> None:
        del handle


@dataclasses.dataclass(eq=False)
class _Staged:
    version: int
    snapshot: tp.Any
    handle: tp.Any
    descriptor: tp.Mapping[str, tp.Any]
    metadata: tp.Mapping[str, tp.Any]
    release: tp.Callable[[tp.Any], None] | None
    refs: int = 1
    released: bool = False


@dataclasses.dataclass(eq=False)
class _OfferRecord:
    offer: WeightOffer
    staged: _Staged
    state: str = "offered"
    outcome: OfferOutcome | None = None
    pulling_since: float | None = None


@dataclasses.dataclass(eq=False)
class _SubscriberRecord:
    name: str
    installed: int | None
    requested: bool = False
    active: _OfferRecord | None = None
    closed: bool = False


def _validate_positive_finite(name: str, value: float | None) -> None:
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be finite and positive, got {value}")


def _close_server_handle(server: tp.Any) -> None:
    if server is None:
        return
    for method_name in ("close", "shutdown"):
        method = getattr(server, method_name, None)
        if callable(method):
            with contextlib.suppress(Exception):
                method()
            return


class WeightPublisher:
    """Thread-safe learner-side publisher of versioned weight snapshots."""

    def __init__(
        self,
        backend: WeightTransportBackend | None = None,
        *,
        pull_timeout: float | None = None,
        watchdog_interval: float | None = None,
        clock: tp.Callable[[], float] = time.monotonic,
        history_size: int = 1024,
    ):
        _validate_positive_finite("pull_timeout", pull_timeout)
        _validate_positive_finite("watchdog_interval", watchdog_interval)
        self.backend: WeightTransportBackend = backend if backend is not None else InProcessWeightTransport()
        self.pull_timeout = pull_timeout
        self._clock = clock
        self._cond = threading.Condition(threading.RLock())
        self._staged: _Staged | None = None
        self._latest_version: int | None = None
        self._subscribers: dict[str, _SubscriberRecord] = {}
        self._offer_ids = itertools.count(1)
        self._to_release: list[_Staged] = []
        self._stalled: list[WeightOffer] = []
        self._history: collections.deque[tuple[int, int, str, OfferOutcome]] = collections.deque(maxlen=history_size)
        self._closed = False
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        if pull_timeout is not None and watchdog_interval is not None:
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                args=(float(watchdog_interval),),
                name="weight-publisher-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    @property
    def latest_version(self) -> int | None:
        with self._cond:
            return self._latest_version

    @property
    def staged_version(self) -> int | None:
        with self._cond:
            return None if self._staged is None else self._staged.version

    @property
    def settlements(self) -> tuple[tuple[int, int, str, OfferOutcome], ...]:
        with self._cond:
            return tuple(self._history)

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def installed_version(self, name: str) -> int | None:
        with self._cond:
            return self._subscribers[name].installed

    def subscribe(self, name: str, *, installed_version: int | None = None) -> WeightSubscriber:
        with self._locked():
            self._ensure_open()
            if name in self._subscribers:
                raise ValueError(f"subscriber {name!r} is already registered")
            self._subscribers[name] = _SubscriberRecord(name=name, installed=installed_version)
        return WeightSubscriber(self, name, installed_version)

    def publish(
        self,
        version: int,
        snapshot: tp.Any,
        *,
        release: tp.Callable[[tp.Any], None] | None = None,
        metadata: tp.Mapping[str, tp.Any] | None = None,
    ) -> None:
        """Stage ``snapshot`` as ``version`` and offer it to requesting subscribers."""
        version = int(version)
        with self._locked():
            self._ensure_open()
            self._raise_stalled_locked()
            if self._latest_version is not None and version <= self._latest_version:
                raise ValueError(f"version must increase: {version} <= {self._latest_version}")
            handle = self.backend.stage(version, snapshot)
            try:
                descriptor = types.MappingProxyType(dict(self.backend.describe(handle)))
                frozen_meta = types.MappingProxyType(dict(metadata or {}))
            except BaseException:
                with contextlib.suppress(Exception):
                    self.backend.release(handle)
                raise
            staged = _Staged(
                version=version,
                snapshot=snapshot,
                handle=handle,
                descriptor=descriptor,
                metadata=frozen_meta,
                release=release,
            )
            previous, self._staged, self._latest_version = self._staged, staged, version
            if previous is not None:
                self._unref_locked(previous)
            for rec in self._subscribers.values():
                if rec.active is not None and rec.active.state == "offered":
                    self._settle_locked(rec.active, OfferOutcome.SUPERSEDED)
                    rec.requested = True
                self._dispatch_locked(rec)
            self._cond.notify_all()

    def check_watchdog(self) -> None:
        with self._locked():
            self._raise_stalled_locked()

    def close(self) -> None:
        with self._locked():
            if self._closed:
                return
            self._closed = True
            for rec in self._subscribers.values():
                if rec.active is not None:
                    self._settle_locked(rec.active, OfferOutcome.CLOSED)
                rec.requested = False
                rec.closed = True
            if self._staged is not None:
                self._unref_locked(self._staged)
                self._staged = None
            self._cond.notify_all()
        self._watchdog_stop.set()
        if self._watchdog_thread is not None and self._watchdog_thread is not threading.current_thread():
            self._watchdog_thread.join(timeout=5.0)

    def __enter__(self) -> WeightPublisher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(self, name: str) -> None:
        with self._locked():
            rec = self._record(name)
            if rec.requested or rec.active is not None:
                raise WeightTransportError(
                    f"subscriber {name!r} already has an outstanding request or unsettled offer; "
                    "settle it before requesting again"
                )
            rec.requested = True
            self._dispatch_locked(rec)
            self._cond.notify_all()

    def _receive(self, name: str, timeout: float | None) -> WeightOffer | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._locked():
            while True:
                rec = self._record(name)
                if rec.active is not None:
                    if rec.active.state == "offered":
                        return rec.active.offer
                    raise WeightTransportError(
                        f"subscriber {name!r} has an active offer {rec.active.offer.offer_id} "
                        f"in state {rec.active.state!r}; settle it before receiving again"
                    )
                if not rec.requested:
                    raise WeightTransportError(f"subscriber {name!r} has no outstanding request to receive on")
                rem = None if deadline is None else deadline - time.monotonic()
                if rem is not None and rem <= 0:
                    return None
                self._cond.wait(timeout=rem)

    def _begin_pull(self, name: str, offer: WeightOffer) -> _Staged:
        with self._locked():
            active = self._active_for(name, offer)
            if active.state != "offered":
                raise WeightTransportError(f"offer {offer.offer_id} is already being pulled")
            self.backend.serve(active.staged.handle, offer.offer_id, self.pull_timeout)
            active.state = "pulling"
            active.pulling_since = self._clock()
            return active.staged

    def _ack(self, name: str, offer: WeightOffer) -> None:
        with self._locked():
            active = self._active_for(name, offer)
            if active.state != "pulling":
                raise WeightTransportError(f"offer {offer.offer_id} must be pulled before it is acknowledged")
            self._settle_locked(active, OfferOutcome.ACKED)
            self._dispatch_locked(self._record(name))

    def _decline(self, name: str, offer: WeightOffer) -> bool:
        with self._locked():
            active = self._record(name).active
            if active is None or active.offer.offer_id != offer.offer_id:
                return False
            self._settle_locked(active, OfferOutcome.DECLINED)
            return True

    def _unsubscribe(self, name: str) -> None:
        with self._locked():
            rec = self._subscribers.pop(name, None)
            if rec is None:
                return
            if rec.active is not None:
                self._settle_locked(rec.active, OfferOutcome.CLOSED)
            rec.requested, rec.closed = False, True
            self._cond.notify_all()

    @contextlib.contextmanager
    def _locked(self) -> tp.Iterator[None]:
        try:
            with self._cond:
                yield
        finally:
            self._drain_releases()

    def _drain_releases(self) -> None:
        with self._cond:
            pending, self._to_release = self._to_release, []
        errors: list[BaseException] = []
        for staged in pending:
            try:
                self.backend.release(staged.handle)
            except BaseException as err:
                errors.append(err)
            if staged.release is not None:
                try:
                    staged.release(staged.snapshot)
                except BaseException as err:
                    errors.append(err)
        if errors:
            raise errors[0]

    def _ensure_open(self) -> None:
        if self._closed:
            raise WeightTransportClosed("weight publisher is closed")

    def _record(self, name: str) -> _SubscriberRecord:
        rec = self._subscribers.get(name)
        if rec is None or rec.closed:
            raise WeightTransportClosed(f"subscriber {name!r} is closed or unknown")
        return rec

    def _active_for(self, name: str, offer: WeightOffer) -> _OfferRecord:
        self._expire_stalled_locked()
        if self._closed:
            raise WeightOfferSettled(f"offer {offer.offer_id} was closed with the publisher", OfferOutcome.CLOSED)
        rec = self._subscribers.get(name)
        active = None if rec is None else rec.active
        if active is None or active.offer.offer_id != offer.offer_id:
            outcome = self._outcome_of(offer.offer_id)
            if outcome is OfferOutcome.STALLED:
                raise WeightTransferStalled(
                    f"offer {offer.offer_id} (version {offer.version}) to {name!r} was settled as stalled "
                    f"after exceeding pull_timeout={self.pull_timeout}s"
                )
            raise WeightOfferSettled(
                f"offer {offer.offer_id} (version {offer.version}) to {name!r} is already settled ({outcome})", outcome
            )
        return active

    def _outcome_of(self, offer_id: int) -> OfferOutcome | None:
        for settled_id, _, _, outcome in reversed(self._history):
            if settled_id == offer_id:
                return outcome
        return None

    def _dispatch_locked(self, rec: _SubscriberRecord) -> None:
        staged = self._staged
        if rec.closed or not rec.requested or rec.active is not None or staged is None:
            return
        if rec.installed is not None and staged.version <= rec.installed:
            return
        offer = WeightOffer(
            offer_id=next(self._offer_ids),
            subscriber=rec.name,
            version=staged.version,
            predecessor=rec.installed,
            descriptor=staged.descriptor,
            metadata=staged.metadata,
        )
        staged.refs += 1
        rec.requested = False
        rec.active = _OfferRecord(offer=offer, staged=staged)

    def _settle_locked(self, active: _OfferRecord, outcome: OfferOutcome) -> bool:
        if active.state == "settled":
            return False
        active.state, active.outcome = "settled", outcome
        rec = self._subscribers.get(active.offer.subscriber)
        if rec is not None and rec.active is active:
            rec.active = None
            if outcome is OfferOutcome.ACKED:
                rec.installed = active.offer.version
        self._history.append((active.offer.offer_id, active.offer.version, active.offer.subscriber, outcome))
        self._unref_locked(active.staged)
        self._cond.notify_all()
        return True

    def _unref_locked(self, staged: _Staged) -> None:
        staged.refs -= 1
        if staged.refs == 0 and not staged.released:
            staged.released = True
            self._to_release.append(staged)

    def _expire_stalled_locked(self) -> None:
        if self.pull_timeout is None:
            return
        now = self._clock()
        for rec in self._subscribers.values():
            a = rec.active
            if (
                a is not None
                and a.state == "pulling"
                and a.pulling_since is not None
                and now - a.pulling_since > self.pull_timeout
            ):
                self._settle_locked(a, OfferOutcome.STALLED)
                self._stalled.append(a.offer)

    def _raise_stalled_locked(self) -> None:
        self._expire_stalled_locked()
        if not self._stalled:
            return
        stalled, self._stalled = self._stalled, []
        detail = ", ".join(f"{o.subscriber!r} (version {o.version})" for o in stalled)
        raise WeightTransferStalled(
            f"weight pull stalled for more than pull_timeout={self.pull_timeout}s: {detail}; "
            "the offers were settled as stalled and their snapshots released"
        )

    def _watchdog_loop(self, interval: float) -> None:
        while not self._watchdog_stop.wait(interval):
            try:
                with self._locked():
                    if self._closed:
                        return
                    self._expire_stalled_locked()
            except Exception:
                logger.warning("WeightPublisher watchdog iteration failed", exc_info=True)


class WeightSubscriber:
    """Sampler-side handle for an in-process subscriber."""

    def __init__(self, publisher: WeightPublisher, name: str, installed_version: int | None):
        self._publisher, self.name, self._installed_version = publisher, name, installed_version

    @property
    def installed_version(self) -> int | None:
        return self._installed_version

    def request(self) -> None:
        self._publisher._request(self.name)

    def receive(self, timeout: float | None = None) -> WeightOffer | None:
        offer = self._publisher._receive(self.name, timeout)
        if offer is not None:
            verify_offer_chain(offer, self._installed_version)
        return offer

    def pull(self, offer: WeightOffer) -> tp.Any:
        return self._publisher._begin_pull(self.name, offer).snapshot

    def ack(self, offer: WeightOffer) -> None:
        self._publisher._ack(self.name, offer)
        self._installed_version = offer.version

    def decline(self, offer: WeightOffer) -> bool:
        return self._publisher._decline(self.name, offer)

    def close(self) -> None:
        self._publisher._unsubscribe(self.name)


_MAX_FRAME_BYTES = 64 << 20
_HANDSHAKE_FRAME_BYTES = 1024
_HANDSHAKE_TIMEOUT = 10.0
_BRIDGE_RECEIVE_POLL_INTERVAL = 0.05
_CLOSE_RPC_TIMEOUT = 2.0
_LEARNER_ROLE = "learner"
_SAMPLER_ROLE = "sampler"


class _PeerDisconnected(Exception):
    pass


def _peer_is_local(sock: socket.socket) -> bool:
    """Whether ``sock`` is a Unix-domain socket or a loopback TCP peer."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is not None and sock.family == af_unix:
        return True
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return False
    import ipaddress

    try:
        addr = ipaddress.ip_address(str(sock.getpeername()[0]).split("%", 1)[0])
        return bool(
            addr.is_loopback
            or (
                isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None and addr.ipv4_mapped.is_loopback
            )
        )
    except (OSError, ValueError):
        return False


def _handshake_mac(token: bytes, role: str, own_nonce: bytes, peer_nonce: bytes) -> str:
    import hashlib
    import hmac

    return hmac.new(token, b"|".join((role.encode("ascii"), own_nonce, peer_nonce)), hashlib.sha256).hexdigest()


class SocketMessageChannel:
    """Length-prefixed JSON messages over a stream socket (thread-safe send/recv)."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()

    @classmethod
    def connect(cls, host: str, port: int, *, timeout: float | None = 30.0) -> SocketMessageChannel:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.settimeout(None)
        return cls(sock)

    def authenticate(self, auth_token: str | bytes | None, *, role: str) -> None:
        """Run role-bound HMAC challenge-response (or enforce local-only peer without token)."""
        if role not in (_LEARNER_ROLE, _SAMPLER_ROLE):
            raise ValueError(f"role must be {_LEARNER_ROLE!r} or {_SAMPLER_ROLE!r}, got {role!r}")
        if auth_token is None:
            if not _peer_is_local(self._sock):
                self.close()
                raise WeightTransportError("weight-transport control channel to a non-loopback peer requires auth_token")
            return
        import hmac
        import secrets

        token = auth_token.encode("utf-8") if isinstance(auth_token, str) else bytes(auth_token)
        if not token:
            self.close()
            raise WeightTransportError("auth_token must not be empty")
        peer_role = _SAMPLER_ROLE if role == _LEARNER_ROLE else _LEARNER_ROLE
        prev_timeout = self._sock.gettimeout()
        deadline = time.monotonic() + _HANDSHAKE_TIMEOUT
        try:
            own_nonce = secrets.token_hex(32).encode("ascii")
            self.send({"op": "hello", "nonce": own_nonce.decode("ascii")}, deadline=deadline)
            hello = self.recv(max_bytes=_HANDSHAKE_FRAME_BYTES, deadline=deadline)
            peer_nonce = str(hello.get("nonce", "")).encode("ascii")
            if hello.get("op") != "hello" or len(peer_nonce) != 64 or peer_nonce == own_nonce:
                raise WeightTransportError("malformed weight-transport handshake")
            self.send({"op": "auth", "mac": _handshake_mac(token, role, own_nonce, peer_nonce)}, deadline=deadline)
            proof = self.recv(max_bytes=_HANDSHAKE_FRAME_BYTES, deadline=deadline)
            expected = _handshake_mac(token, peer_role, peer_nonce, own_nonce)
            if proof.get("op") != "auth" or not hmac.compare_digest(str(proof.get("mac", "")), expected):
                raise WeightTransportError("weight-transport peer failed authentication")
        except (WeightTransportError, OSError, ValueError, UnicodeError) as err:
            self.close()
            if isinstance(err, WeightTransportError):
                raise
            raise WeightTransportError(f"weight-transport handshake failed: {err}") from err
        self._sock.settimeout(prev_timeout)

    def send(self, message: tp.Mapping[str, tp.Any], *, deadline: float | None = None) -> None:
        payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if len(payload) > _MAX_FRAME_BYTES:
            raise WeightTransportError(f"control message of {len(payload)} bytes exceeds {_MAX_FRAME_BYTES}")
        frame = struct.pack(">I", len(payload)) + payload
        with self._send_lock:
            prev_timeout: float | None = None
            restore = False
            try:
                if deadline is None:
                    self._sock.sendall(frame)
                else:
                    prev_timeout, restore = self._sock.gettimeout(), True
                    view, sent = memoryview(frame), 0
                    while sent < len(view):
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError("control channel send timed out")
                        self._sock.settimeout(rem)
                        written = self._sock.send(view[sent:])
                        if written <= 0:
                            raise WeightTransportClosed("control channel closed by peer")
                        sent += written
            except WeightTransportClosed:
                raise
            except OSError as err:
                raise WeightTransportClosed(f"control channel send failed: {err}") from err
            finally:
                if restore:
                    with contextlib.suppress(OSError):
                        self._sock.settimeout(prev_timeout)

    def recv(self, *, max_bytes: int = _MAX_FRAME_BYTES, deadline: float | None = None) -> dict[str, tp.Any]:
        with self._recv_lock:
            prev_timeout: float | None = None
            restore = False
            try:
                if deadline is not None:
                    try:
                        prev_timeout, restore = self._sock.gettimeout(), True
                    except OSError as err:
                        raise WeightTransportClosed(f"control channel recv failed: {err}") from err
                (size,) = struct.unpack(">I", self._recv_exact(4, deadline=deadline))
                if size > max_bytes:
                    raise WeightTransportError(f"control message of {size} bytes exceeds {max_bytes}")
                raw = self._recv_exact(size, deadline=deadline)
                try:
                    message = json.loads(raw.decode("utf-8"))
                except (UnicodeError, ValueError) as err:
                    raise WeightTransportError(f"malformed control message: {err}") from err
                if not isinstance(message, dict):
                    raise WeightTransportError("control message is not a JSON object")
                return message
            finally:
                if restore:
                    with contextlib.suppress(OSError):
                        self._sock.settimeout(prev_timeout)

    def _recv_exact(self, size: int, *, deadline: float | None = None) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise WeightTransportClosed("control channel recv timed out")
                self._sock.settimeout(rem)
            try:
                chunk = self._sock.recv(size - len(chunks))
            except OSError as err:
                raise WeightTransportClosed(f"control channel recv failed: {err}") from err
            if not chunk:
                raise WeightTransportClosed("control channel closed by peer")
            chunks.extend(chunk)
        return bytes(chunks)

    def is_peer_closed(self) -> bool:
        with self._recv_lock:
            try:
                fd = self._sock.fileno()
            except OSError:
                return True
            if fd < 0:
                return True
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(fd, selectors.EVENT_READ)
                    if not sel.select(timeout=0):
                        return False
            except (OSError, ValueError):
                return True
            try:
                return len(self._sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))) == 0
            except BlockingIOError:
                return False
            except OSError:
                return True

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()


_REMOTE_ERRORS: dict[str, type[WeightTransportError]] = {
    cls.__name__: cls
    for cls in (
        WeightTransportError,
        WeightTransportClosed,
        WeightVersionChainError,
        WeightTransferStalled,
        WeightOfferSettled,
    )
}


class RemoteSubscriberBridge:
    """Learner-side endpoint serving one remote subscriber over a :class:`SocketMessageChannel`."""

    def __init__(
        self,
        publisher: WeightPublisher,
        channel: SocketMessageChannel,
        name: str,
        *,
        installed_version: int | None = None,
        auth_token: str | bytes | None = None,
    ):
        self._publisher, self._channel, self._auth_token = publisher, channel, auth_token
        self.authenticated = threading.Event()
        self.auth_error: WeightTransportError | None = None
        self._closed = False
        self._subscriber = publisher.subscribe(name, installed_version=installed_version)
        self._offers: dict[int, WeightOffer] = {}
        self._thread = threading.Thread(target=self._serve, name=f"weight-bridge-{name}", daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def close(self, timeout: float | None = 5.0) -> None:
        self._closed = True
        self._subscriber.close()
        self._channel.close()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def _serve(self) -> None:
        try:
            try:
                self._channel.authenticate(self._auth_token, role=_LEARNER_ROLE)
            except WeightTransportError as err:
                self.auth_error = err
                return
            self.authenticated.set()
            while True:
                try:
                    msg = self._channel.recv()
                except WeightTransportClosed:
                    return
                except (WeightTransportError, ValueError, UnicodeError) as err:
                    logger.warning(
                        "Closing weight-transport bridge %r after invalid frame: %s", self._subscriber.name, err
                    )
                    return
                op = msg.get("op")
                try:
                    reply = self._handle(op, msg)
                except _PeerDisconnected:
                    return
                except WeightTransportError as err:
                    reply = {"ok": False, "error": type(err).__name__, "message": str(err)}
                    if isinstance(err, WeightOfferSettled) and err.outcome is not None:
                        reply["outcome"] = str(err.outcome)
                except Exception as err:
                    reply = {"ok": False, "error": "WeightTransportError", "message": f"{type(err).__name__}: {err}"}
                try:
                    self._channel.send(reply)
                except WeightTransportClosed:
                    return
                if op == "close":
                    return
        finally:
            self._offers.clear()
            self._subscriber.close()
            self._channel.close()

    def _handle(self, op: str | None, message: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
        if op == "request":
            self._subscriber.request()
            return {"ok": True}
        if op == "receive":
            timeout = message.get("timeout")
            if timeout is not None and float(timeout) <= 0:
                if self._closed or self._channel.is_peer_closed():
                    raise _PeerDisconnected()
                offer = self._publisher._receive(self._subscriber.name, 0.0)
            else:
                deadline = None if timeout is None else time.monotonic() + float(timeout)
                offer = None
                while True:
                    if self._closed or self._channel.is_peer_closed():
                        raise _PeerDisconnected()
                    step_t = (
                        _BRIDGE_RECEIVE_POLL_INTERVAL
                        if deadline is None
                        else min(deadline - time.monotonic(), _BRIDGE_RECEIVE_POLL_INTERVAL)
                    )
                    if deadline is not None and step_t <= 0:
                        break
                    offer = self._publisher._receive(self._subscriber.name, step_t)
                    if offer is not None or (deadline is not None and time.monotonic() >= deadline):
                        break
            if offer is None:
                return {"ok": True, "offer": None}
            self._offers.clear()
            self._offers[offer.offer_id] = offer
            return {"ok": True, "offer": offer.to_wire()}
        if op in ("begin", "ack", "decline"):
            offer_id = int(message["offer_id"])
            offer = self._offers.get(offer_id)
            if offer is None:
                if op == "decline":
                    with self._publisher._locked():
                        self._publisher._record(self._subscriber.name)
                    return {"ok": True, "declined": False}
                with self._publisher._cond:
                    outcome = self._publisher._outcome_of(offer_id)
                if outcome is OfferOutcome.STALLED:
                    raise WeightTransferStalled(f"offer {offer_id} was settled as stalled")
                raise WeightOfferSettled(f"unknown offer {offer_id}", outcome)
            if op == "decline":
                self._offers.pop(offer.offer_id, None)
                return {"ok": True, "declined": self._subscriber.decline(offer)}
            try:
                (self._subscriber.pull if op == "begin" else self._subscriber.ack)(offer)
            except (WeightOfferSettled, WeightTransferStalled):
                self._offers.pop(offer.offer_id, None)
                raise
            if op == "ack":
                self._offers.pop(offer.offer_id, None)
            return {"ok": True}
        if op == "close":
            return {"ok": True}
        raise WeightTransportError(f"unknown op {op!r}")


class _PayloadFetcher(tp.Protocol):
    def fetch(self, offer: WeightOffer, *, timeout: float | None) -> tp.Any: ...


class RemoteWeightSubscriber:
    """Sampler-side remote subscriber talking to a :class:`RemoteSubscriberBridge`."""

    def __init__(
        self,
        channel: SocketMessageChannel,
        fetcher: _PayloadFetcher | None = None,
        *,
        installed_version: int | None = None,
        pull_timeout: float | None = None,
        auth_token: str | bytes | None = None,
    ):
        channel.authenticate(auth_token, role=_SAMPLER_ROLE)
        self._channel, self._fetcher = channel, fetcher
        self._installed_version, self._pull_timeout = installed_version, pull_timeout
        self._lock = threading.Lock()
        self._closed = False

    @property
    def installed_version(self) -> int | None:
        return self._installed_version

    def _call(self, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
        with self._lock:
            if self._closed:
                raise WeightTransportClosed("remote subscriber is closed")
            self._channel.send(message)
            reply = self._channel.recv()
        if not reply.get("ok"):
            cls = _REMOTE_ERRORS.get(str(reply.get("error")), WeightTransportError)
            if cls is WeightOfferSettled:
                outcome = reply.get("outcome")
                raise WeightOfferSettled(str(reply.get("message")), None if outcome is None else OfferOutcome(outcome))
            raise cls(str(reply.get("message")))
        return reply

    def request(self) -> None:
        self._call({"op": "request"})

    def receive(self, timeout: float | None = None) -> WeightOffer | None:
        reply = self._call({"op": "receive", "timeout": timeout})
        if reply.get("offer") is None:
            return None
        offer = WeightOffer.from_wire(reply["offer"])
        verify_offer_chain(offer, self._installed_version)
        return offer

    def pull(self, offer: WeightOffer) -> tp.Any:
        if self._fetcher is None:
            raise WeightTransportError("RemoteWeightSubscriber.pull requires a fetcher")
        self._call({"op": "begin", "offer_id": offer.offer_id})
        return self._fetcher.fetch(offer, timeout=self._pull_timeout)

    def ack(self, offer: WeightOffer) -> None:
        self._call({"op": "ack", "offer_id": offer.offer_id})
        self._installed_version = offer.version

    def decline(self, offer: WeightOffer) -> bool:
        return bool(self._call({"op": "decline", "offer_id": offer.offer_id}).get("declined"))

    def close(self) -> None:
        if self._lock.acquire(blocking=False):
            try:
                if self._closed:
                    return
                self._closed = True
                deadline = time.monotonic() + _CLOSE_RPC_TIMEOUT
                with contextlib.suppress(WeightTransportError):
                    self._channel.send({"op": "close"}, deadline=deadline)
                    self._channel.recv(deadline=deadline)
            finally:
                self._channel.close()
                self._lock.release()
        else:
            self._closed = True
            self._channel.close()


@dataclasses.dataclass(frozen=True, slots=True)
class LeafSpec:
    """Shape, dtype and sharding description of one transferred leaf."""

    shape: tuple[int, ...]
    dtype: str
    sharding: tp.Mapping[str, tp.Any] | None

    def to_wire(self) -> dict[str, tp.Any]:
        return {"shape": list(self.shape), "dtype": self.dtype, "sharding": self.sharding}

    @classmethod
    def from_wire(cls, data: tp.Mapping[str, tp.Any]) -> LeafSpec:
        return cls(shape=tuple(int(d) for d in data["shape"]), dtype=str(data["dtype"]), sharding=data.get("sharding"))


_DEFAULT_TRANSFER_PULL_TIMEOUT = 300.0


def _describe_sharding(sharding: tp.Any) -> dict[str, tp.Any] | None:
    if sharding is None:
        return None
    from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding

    if isinstance(sharding, NamedSharding):
        spec: list[tp.Any] = []
        for entry in sharding.spec:
            if entry is PartitionSpec.UNCONSTRAINED:
                raise WeightTransportError("PartitionSpec.UNCONSTRAINED is not supported for weight transfer")
            if isinstance(entry, tuple):
                if any(sub is PartitionSpec.UNCONSTRAINED or not isinstance(sub, str) for sub in entry):
                    raise WeightTransportError(f"unsupported PartitionSpec axis tuple {entry!r} for weight transfer")
                spec.append(list(entry))
            elif entry is None or isinstance(entry, str):
                spec.append(entry)
            else:
                raise WeightTransportError(f"unsupported PartitionSpec entry {entry!r} for weight transfer")
        return {
            "kind": "named",
            "axis_names": list(sharding.mesh.axis_names),
            "mesh_shape": [int(s) for s in sharding.mesh.devices.shape],
            "spec": spec,
        }
    device_set = getattr(sharding, "device_set", None)
    if isinstance(sharding, SingleDeviceSharding) or (device_set is not None and len(device_set) == 1):
        return None
    raise WeightTransportError(
        f"unsupported multi-device sharding {type(sharding).__name__}; "
        "only NamedSharding and single-device shardings are supported for weight transfer"
    )


def _uuid(offer_id: int, leaf_index: int) -> int:
    return (int(offer_id) << 24) | int(leaf_index)


@dataclasses.dataclass(eq=False)
class _JaxStaged:
    leaves: list[tp.Any]
    descriptor: dict[str, tp.Any]


class JaxTransferServerBackend:
    """Publisher backend serving snapshot leaves through ``jax.experimental.transfer``."""

    def __init__(
        self,
        server: tp.Any = None,
        *,
        address: str = "127.0.0.1:0",
        transport_addresses: tp.Sequence[str] = ("127.0.0.1:0",),
        device: tp.Any = None,
        default_pull_timeout: float = _DEFAULT_TRANSFER_PULL_TIMEOUT,
    ):
        _validate_positive_finite("default_pull_timeout", default_pull_timeout)
        self.server = _start_transfer_server(address, transport_addresses, device) if server is None else server
        self._address: str = self.server.address()
        self.default_pull_timeout = float(default_pull_timeout)
        self._closed = False

    @property
    def address(self) -> str:
        if self._closed or self.server is None:
            raise WeightTransportClosed("JaxTransferServerBackend is closed")
        return self._address

    def stage(self, version: int, snapshot: tp.Any) -> _JaxStaged:
        import jax

        del version
        if self._closed or self.server is None:
            raise WeightTransportClosed("JaxTransferServerBackend is closed")
        leaves, treedef = jax.tree.flatten(snapshot)
        if len(leaves) >= 1 << 24:
            raise ValueError(f"snapshot has too many leaves ({len(leaves)})")
        for idx, leaf in enumerate(leaves):
            if not isinstance(leaf, jax.Array):
                raise TypeError(f"snapshot leaf {idx} is {type(leaf).__name__}; every leaf must be a jax.Array")
        try:
            encoded_td: str | None = base64.b64encode(treedef.serialize_using_proto()).decode("ascii")
        except Exception:
            encoded_td = None
        specs = [
            LeafSpec(tuple(int(d) for d in leaf.shape), str(leaf.dtype), _describe_sharding(leaf.sharding)).to_wire()
            for leaf in leaves
        ]
        return _JaxStaged(
            leaves=list(leaves),
            descriptor={"kind": "jax_transfer", "address": self._address, "treedef": encoded_td, "leaves": specs},
        )

    def describe(self, handle: _JaxStaged) -> tp.Mapping[str, tp.Any]:
        return handle.descriptor

    def serve(self, handle: _JaxStaged, offer_id: int, timeout: float | None) -> None:
        import datetime

        server = self.server
        if self._closed or server is None:
            raise WeightTransportClosed("JaxTransferServerBackend is closed")
        eff_timeout = self.default_pull_timeout if timeout is None else float(timeout)
        _validate_positive_finite("pull timeout", eff_timeout)
        deadline = datetime.datetime.now() + datetime.timedelta(seconds=eff_timeout)
        for idx, leaf in enumerate(handle.leaves):
            if self._closed:
                raise WeightTransportClosed("JaxTransferServerBackend is closed")
            server.await_pull(_uuid(offer_id, idx), [leaf], timeout=deadline)

    def release(self, handle: _JaxStaged) -> None:
        handle.leaves.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        server, self.server = self.server, None
        _close_server_handle(server)

    def __enter__(self) -> JaxTransferServerBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _start_transfer_server(address: str, transport_addresses: tp.Sequence[str], device: tp.Any) -> tp.Any:
    import jax
    from jax.experimental import transfer

    device = device if device is not None else jax.local_devices()[0]
    return transfer.start_transfer_server(device.client, address, list(transport_addresses))


class JaxTransferClient:
    """Subscriber-side fetcher pulling leaves served by a :class:`JaxTransferServerBackend`."""

    def __init__(
        self,
        server: tp.Any = None,
        *,
        mesh: tp.Any = None,
        sharding_resolver: tp.Callable[[int, LeafSpec], tp.Any] | None = None,
        treedef: tp.Any = None,
        address: str = "127.0.0.1:0",
        transport_addresses: tp.Sequence[str] = ("127.0.0.1:0",),
        device: tp.Any = None,
    ):
        self.server = _start_transfer_server(address, transport_addresses, device) if server is None else server
        self._mesh, self._resolver, self._treedef, self._device = mesh, sharding_resolver, treedef, device
        self._lock = threading.Lock()
        self._closed = False
        self._connections: dict[str, tp.Any] = {}

    def _connection(self, address: str) -> tp.Any:
        with self._lock:
            if self._closed or self.server is None:
                raise WeightTransportClosed("JaxTransferClient is closed")
            conn = self._connections.get(address)
            if conn is None:
                conn = self._connections[address] = self.server.connect(address)
            return conn

    def _evict_connection(self, address: str, connection: tp.Any) -> None:
        with self._lock:
            if self._connections.get(address) is connection:
                self._connections.pop(address, None)
        close_fn = getattr(connection, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conns = list(self._connections.values())
            self._connections.clear()
            server, self.server = self.server, None
        for conn in conns:
            close_fn = getattr(conn, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()
        _close_server_handle(server)

    def __enter__(self) -> JaxTransferClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _sharding(self, index: int, spec: LeafSpec) -> tp.Any:
        import jax
        from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding

        if self._resolver is not None:
            return self._resolver(index, spec)
        desc = spec.sharding
        if desc is not None and desc.get("kind") == "named":
            if self._mesh is None:
                raise WeightTransportError(f"leaf {index} is mesh-sharded; pass mesh= or sharding_resolver=")
            if list(self._mesh.axis_names) != list(desc["axis_names"]):
                raise WeightTransportError(
                    f"leaf {index}: receiver mesh axes {list(self._mesh.axis_names)} differ from sender axes {desc['axis_names']}"
                )
            return NamedSharding(
                self._mesh, PartitionSpec(*(tuple(e) if isinstance(e, list) else e for e in desc["spec"]))
            )
        return SingleDeviceSharding(self._device if self._device is not None else jax.local_devices()[0])

    def fetch(self, offer: WeightOffer, *, timeout: float | None) -> tp.Any:
        import jax
        import jax.numpy as jnp

        desc = offer.descriptor
        if desc.get("kind") != "jax_transfer":
            raise WeightTransportError(f"offer {offer.offer_id} is not a jax-transfer offer: {desc.get('kind')}")
        treedef = self._treedef
        if treedef is None:
            encoded = desc.get("treedef")
            if encoded is None:
                raise WeightTransportError("sender treedef is not serializable; pass treedef= to JaxTransferClient")
            treedef = jax.tree_util.PyTreeDef.deserialize_using_proto(
                jax.tree_util.default_registry, base64.b64decode(encoded)
            )
        address = str(desc["address"])
        conn = self._connection(address)
        deadline = None if timeout is None else time.monotonic() + timeout
        leaves: list[tp.Any] = []
        try:
            for idx, wire in enumerate(desc["leaves"]):
                spec = LeafSpec.from_wire(wire)
                target = jax.ShapeDtypeStruct(spec.shape, jnp.dtype(spec.dtype), sharding=self._sharding(idx, spec))
                leaves.append(self._pull_leaf(conn, offer, idx, target, deadline))
        except BaseException:
            leaves.clear()
            self._evict_connection(address, conn)
            raise
        return jax.tree.unflatten(treedef, leaves)

    def _pull_leaf(self, connection: tp.Any, offer: WeightOffer, index: int, target: tp.Any, deadline) -> tp.Any:
        import datetime

        import jax

        pull_uuid = _uuid(offer.offer_id, index)
        stall_msg = f"pull of leaf {index} of offer {offer.offer_id} (version {offer.version}) did not finish within the pull timeout"
        if deadline is None:
            try:
                (array,) = connection.pull(pull_uuid, [target])
                return jax.block_until_ready(array)
            except Exception as err:
                raise WeightTransportError(f"pull of leaf {index} of offer {offer.offer_id} failed") from err

        rem = deadline - time.monotonic()
        if rem <= 0:
            raise WeightTransferStalled(stall_msg)
        pull_deadline = datetime.datetime.now() + datetime.timedelta(seconds=rem)
        result: list[tp.Any] = []
        failure: list[BaseException] = []

        def run() -> None:
            try:
                (array,) = connection.pull(pull_uuid, [target], timeout=pull_deadline)
                result.append(jax.block_until_ready(array))
            except BaseException as err:
                failure.append(err)

        worker = threading.Thread(target=run, name=f"weight-pull-{offer.offer_id}-{index}", daemon=True)
        worker.start()
        worker.join(max(0.0, deadline - time.monotonic()))
        if worker.is_alive():
            raise WeightTransferStalled(stall_msg)
        if failure:
            if isinstance(failure[0], TimeoutError) or time.monotonic() >= deadline:
                raise WeightTransferStalled(stall_msg) from failure[0]
            raise WeightTransportError(f"pull of leaf {index} of offer {offer.offer_id} failed") from failure[0]
        return result[0]
