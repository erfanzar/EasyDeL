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

"""Unified eSurge request plane: leader owns scheduling, origins render local outputs."""

from __future__ import annotations

import itertools
import queue
import re
import threading
import time
import typing
import zlib

import msgspec

from ..engine_types import EngineCoreOutput, EngineCoreOutputs
from ..logger import logger
from . import wire

if typing.TYPE_CHECKING:
    from ..request import AdmissionRecord
    from .zmq_coordinator import ZmqLeaderCoordinator, ZmqWorkerCoordinator

_STOP = object()
_AUTO_ID_PATTERN = re.compile(r"^req-\d{10}$")
_LOCAL = None


class RequestPlaneError(RuntimeError):
    """Fail-fast error raised when remote admission, transport, or lockstep coalescing fails."""


class RequestPlaneUnavailable(RequestPlaneError):
    """Retryable error raised when the owner's control endpoint is not reachable yet."""


def _is_coalescable_id(request_id: str) -> bool:
    return _AUTO_ID_PATTERN.match(request_id) is not None


def _group_by_parent(scheduler_requests: list[AdmissionRecord]) -> list[tuple[str, list[AdmissionRecord]]]:
    groups: dict[str, list[AdmissionRecord]] = {}
    for req in scheduler_requests:
        groups.setdefault(req.parent_request_id or req.request_id, []).append(req)
    return list(groups.items())


def _rename_output(engine_output: EngineCoreOutput, request_id: str) -> EngineCoreOutput:
    return msgspec.structs.replace(engine_output, request_id=request_id)


def _wrap_outputs(outputs: list[EngineCoreOutput], finished: set[str] | None = None) -> dict[int, EngineCoreOutputs]:
    return {0: EngineCoreOutputs(outputs=outputs, timestamp=time.perf_counter(), finished_requests=finished or None)}


class _CoalesceEntry:
    """One logical cross-rank shared request group tracked by :class:`OwnerRequestPlane`."""

    __slots__ = (
        "finished_at",
        "finished_suffixes",
        "key",
        "local_direct",
        "log",
        "scheduled_parent",
        "scheduler_finished",
        "seen_identities",
        "subscribers",
        "suffixes",
    )

    def __init__(self, key: tuple[int, str], scheduled_parent: str, suffixes: list[str], local_direct: bool) -> None:
        self.key, self.scheduled_parent, self.suffixes, self.local_direct = key, scheduled_parent, suffixes, local_direct
        self.subscribers: dict[tuple[bytes | None, str], bool] = {}
        self.seen_identities: set[bytes | None] = set()
        self.log: dict[str, list[EngineCoreOutput]] = {s: [] for s in suffixes}
        self.finished_suffixes: set[str] = set()
        self.scheduler_finished: set[str] = set()
        self.finished_at: float | None = None

    @property
    def all_finished(self) -> bool:
        return len(self.finished_suffixes | self.scheduler_finished) >= len(self.suffixes)

    def build_replay(self, parent_id: str) -> tuple[list[EngineCoreOutput], set[str] | None]:
        outputs: list[EngineCoreOutput] = []
        finished: set[str] = set()
        for suffix in self.suffixes:
            sub_id = parent_id + suffix
            outputs.extend(_rename_output(out, sub_id) for out in self.log[suffix])
            if suffix in self.scheduler_finished:
                finished.add(sub_id)
        return outputs, (finished or None)


class OwnerRequestPlane:
    """Leader-side request plane: admits remote/coalesced requests and tees outputs to subscribers."""

    owns_scheduling = True

    def __init__(
        self,
        *,
        coordinator: ZmqLeaderCoordinator,
        scheduler_submit: typing.Callable[[list[AdmissionRecord]], None],
        abort_request: typing.Callable[[str], None],
        apply_stop_strings: typing.Callable[[dict[str, str]], None],
        submit_local_outputs: typing.Callable[[dict[int, EngineCoreOutputs]], None],
        next_arrival_stamp: typing.Callable[[], float],
        retention_s: float = 120.0,
        info: typing.Callable[..., None],
    ) -> None:
        self._coordinator, self._scheduler_submit = coordinator, scheduler_submit
        self._abort_request, self._apply_stop_strings = abort_request, apply_stop_strings
        self._submit_local_outputs, self._next_arrival_stamp = submit_local_outputs, next_arrival_stamp
        self._retention_s, self._info = float(retention_s), info
        self._world_size = int(getattr(coordinator, "world_size", 1))
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._out_seq = 0
        self._peer_out_seq: dict[bytes, int] = {}
        self._lock = threading.RLock()
        self._owner_to_origin: dict[str, tuple[bytes, str]] = {}
        self._origin_to_owner: dict[tuple[bytes, str], str] = {}
        self._children: dict[str, set[str]] = {}
        self._owner_child_to_parent: dict[str, str] = {}
        self._parents: dict[str, tuple[bytes, str]] = {}
        self._entries: dict[tuple[int, str], _CoalesceEntry] = {}
        self._by_counter: dict[int, str] = {}
        self._scheduled_children: dict[str, tuple[_CoalesceEntry, str]] = {}
        self._subscriber_children: dict[tuple[bytes | None, str], tuple[_CoalesceEntry, str, str]] = {}
        self._local_coalesce_counter = itertools.count(1)
        self.needs_tee = False
        self.stats = {"remote_admits": 0, "scheduled_groups": 0, "coalesced_attaches": 0, "replayed_attaches": 0}
        coordinator.set_plane_handler(self.handle_inbound)
        if hasattr(coordinator, "set_client_evict_handler"):
            coordinator.set_client_evict_handler(self.handle_client_evicted)

    def ensure_started(self) -> None:
        """Start the ingest thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="eSurgePlaneIngest", daemon=True)
        self._thread.start()
        self._info("Request plane (owner): ingest thread started (world_size=%d)", self._world_size)

    def shutdown(self) -> None:
        """Stop the ingest thread gracefully."""
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        self._queue.put(_STOP)
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning("Request-plane ingest thread did not stop gracefully")
            return
        if self._thread is thread:
            self._thread = None
        self._info("Request plane (owner): ingest thread stopped")

    def reset(self) -> None:
        """Clear every remote mapping, coalesce group, and sequence counter."""
        with self._lock:
            for tbl in (
                self._owner_to_origin,
                self._origin_to_owner,
                self._children,
                self._owner_child_to_parent,
                self._parents,
                self._entries,
                self._by_counter,
                self._scheduled_children,
                self._subscriber_children,
                self._peer_out_seq,
            ):
                tbl.clear()
            self._local_coalesce_counter, self._out_seq, self.needs_tee = itertools.count(1), 0, False

    def handle_inbound(self, identity: bytes, message: wire.WireMessage, payload: bytes | None) -> None:
        self._queue.put(("wire", identity, message, payload))

    def handle_client_evicted(self, identity: bytes) -> None:
        self._queue.put(("client_evicted", identity, None, None))

    def tee_outputs(self, engine_outputs) -> None:
        self._queue.put(("outputs", None, engine_outputs, None))

    def _rollback_local_admit(
        self, created: list[_CoalesceEntry], attached: list[tuple[_CoalesceEntry, str, bool]]
    ) -> None:
        for entry in created:
            self._retire_entry(entry)
        for entry, parent_id, was_seen in attached:
            self._detach(entry, _LOCAL, parent_id)
            if not was_seen:
                entry.seen_identities.discard(_LOCAL)

    def _register_scheduled_entry_locked(
        self,
        key: tuple[int, str],
        scheduled_parent: str,
        suffixes: list[str],
        *,
        identity: bytes | None,
        parent_id: str,
        local_direct: bool,
    ) -> _CoalesceEntry:
        entry = _CoalesceEntry(key, scheduled_parent, suffixes, local_direct)
        self._entries[key] = entry
        self._by_counter[key[0]] = key[1]
        self.needs_tee = True
        self._attach(entry, identity, parent_id, direct=local_direct)
        for suffix in suffixes:
            self._scheduled_children[scheduled_parent + suffix] = (entry, suffix)
        self.stats["scheduled_groups"] += 1
        return entry

    def _attach_replay_locked(
        self, entry: _CoalesceEntry, identity: bytes | None, parent_id: str
    ) -> tuple[list[EngineCoreOutput], set[str] | None]:
        self._attach(entry, identity, parent_id, direct=False)
        outputs, finished = entry.build_replay(parent_id)
        if outputs or finished:
            self.stats["replayed_attaches"] += 1
        self.stats["coalesced_attaches"] += 1
        return outputs, finished

    def admit_local(self, scheduler_requests: list[AdmissionRecord]) -> None:
        """Admit owner-local requests, coalescing auto-id groups and replaying late attaches."""
        from ..engine.admission import compute_admission_key

        to_schedule: list[AdmissionRecord] = []
        created: list[_CoalesceEntry] = []
        attached: list[tuple[_CoalesceEntry, str, bool]] = []
        pending_replays: list[tuple[list[EngineCoreOutput], set[str] | None]] = []
        with self._lock:
            try:
                for parent_id, requests in _group_by_parent(scheduler_requests):
                    if not _is_coalescable_id(parent_id):
                        to_schedule.extend(requests)
                        continue
                    counter = next(self._local_coalesce_counter)
                    content_hash = compute_admission_key(
                        requests[0].prompt_token_ids, requests[0].sampling_params, len(requests)
                    )
                    entry = self._lookup_entry(counter, content_hash, origin="owner-local")
                    if entry is None:
                        suffixes = [req.request_id[len(parent_id) :] for req in requests]
                        created.append(
                            self._register_scheduled_entry_locked(
                                (counter, content_hash),
                                parent_id,
                                suffixes,
                                identity=_LOCAL,
                                parent_id=parent_id,
                                local_direct=True,
                            )
                        )
                        to_schedule.extend(requests)
                    else:
                        attached.append((entry, parent_id, _LOCAL in entry.seen_identities))
                        outputs, finished = self._attach_replay_locked(entry, _LOCAL, parent_id)
                        if outputs or finished:
                            pending_replays.append((outputs, finished))
            except BaseException:
                self._rollback_local_admit(created, attached)
                raise
            for outputs, finished in pending_replays:
                self._submit_local_outputs(_wrap_outputs(outputs, finished))
        if to_schedule:
            try:
                self._scheduler_submit(to_schedule)
            except BaseException:
                with self._lock:
                    self._rollback_local_admit(created, attached)
                raise

    def translate_local_stop_hits(self, stop_string_finishes: dict[str, str]) -> dict[str, str]:
        """Translate owner-local stop-string hits to scheduled IDs and propagate coalesced finishes."""
        coalesced_finished: list[str] = []
        with self._lock:
            if not self._subscriber_children:
                return stop_string_finishes
            translated: dict[str, str] = {}
            for request_id, stop_string in stop_string_finishes.items():
                if (mapped := self._subscriber_children.get((_LOCAL, request_id))) is not None:
                    scheduled_id = mapped[0].scheduled_parent + mapped[1]
                    translated[scheduled_id] = stop_string
                    coalesced_finished.append(scheduled_id)
                else:
                    translated[request_id] = stop_string
        if coalesced_finished:
            self._enqueue_coalesced_finished(_LOCAL, coalesced_finished)
        return translated

    def _enqueue_coalesced_finished(self, source_identity: bytes | None, scheduled_ids: list[str]) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(("coalesced_finished", source_identity, list(scheduled_ids), None))
        else:
            self._handle_coalesced_finished(source_identity, scheduled_ids)

    def _mark_suffix_done(self, entry: _CoalesceEntry, suffix: str, bucket: set[str]) -> None:
        bucket.add(suffix)
        if entry.all_finished and entry.finished_at is None:
            entry.finished_at = time.monotonic()

    def _abort_coalesced_locked(self, identity: bytes | None, request_id: str) -> tuple[list[str], list[str]]:
        by_entry: dict[int, tuple[_CoalesceEntry, str, list[str]]] = {}
        for key, (entry, suffix, parent_id) in list(self._subscriber_children.items()):
            if key[0] == identity and (key[1] == request_id or parent_id == request_id):
                by_entry.setdefault(id(entry), (entry, parent_id, []))[2].append(suffix)
        if not by_entry:
            return [], []

        scheduled_aborts: list[str] = []
        local_direct_finished: list[str] = []
        for entry, parent_id, popped in by_entry.values():
            for suffix in popped:
                self._subscriber_children.pop((identity, parent_id + suffix), None)
            if not any((identity, parent_id + s) in self._subscriber_children for s in entry.suffixes):
                entry.subscribers.pop((identity, parent_id), None)

            if identity is _LOCAL and entry.local_direct:
                if not entry.subscribers:
                    if not entry.all_finished or len(entry.seen_identities) >= self._world_size:
                        self._retire_entry(entry)
                    continue
                for suffix in popped:
                    if suffix not in entry.finished_suffixes and suffix not in entry.scheduler_finished:
                        local_direct_finished.append(entry.scheduled_parent + suffix)
                continue

            if not entry.subscribers and not entry.all_finished:
                scheduled_aborts.append(entry.scheduled_parent)
                self._retire_entry(entry)
                continue
            for suffix in popped:
                if (
                    suffix not in entry.finished_suffixes
                    and suffix not in entry.scheduler_finished
                    and not any(v[0] is entry and v[1] == suffix for v in self._subscriber_children.values())
                ):
                    self._mark_suffix_done(entry, suffix, entry.scheduler_finished)
                    scheduled_aborts.append(entry.scheduled_parent + suffix)
        return scheduled_aborts, local_direct_finished

    def notify_local_abort(self, request_id: str) -> None:
        """Detach the local subscriber from any coalesced group and abort orphaned rows."""
        with self._lock:
            scheduled_aborts, local_direct_finished = self._abort_coalesced_locked(_LOCAL, request_id)
        if local_direct_finished:
            self._enqueue_coalesced_finished(_LOCAL, local_direct_finished)
        for scheduled_abort in scheduled_aborts:
            self._abort_request(scheduled_abort)

    def _loop(self) -> None:
        next_sweep = time.monotonic()
        while True:
            if (now := time.monotonic()) >= next_sweep:
                self._sweep_retention()
                next_sweep = now + 1.0
            try:
                item = self._queue.get(timeout=max(0.0, next_sweep - time.monotonic()))
            except queue.Empty:
                self._sweep_retention()
                continue
            try:
                if item is _STOP:
                    return
                kind, identity, message, payload = item
                if kind == "wire":
                    self._dispatch_wire(identity, message, payload)
                elif kind == "outputs":
                    self._fan_out(message)
                elif kind == "client_evicted":
                    self._handle_client_evicted(identity)
                elif kind == "coalesced_finished":
                    self._handle_coalesced_finished(identity, message)
            except Exception:
                logger.exception("Request-plane ingest failed on %r", item[0] if isinstance(item, tuple) else item)
            finally:
                self._queue.task_done()

    def _dispatch_wire(self, identity: bytes, message: wire.WireMessage, payload: bytes | None) -> None:
        if isinstance(message, wire.Admit):
            self._handle_admit(identity, message, payload)
        elif isinstance(message, wire.AbortReq):
            self._handle_abort(identity, message)
        elif isinstance(message, wire.StopHit):
            self._handle_stop_hit(identity, message)
        else:
            logger.warning("Request plane: ignoring unexpected %s", type(message).__name__)

    def _lookup_entry(self, counter: int, content_hash: str, *, origin: str) -> _CoalesceEntry | None:
        if (known := self._by_counter.get(counter)) is not None and known != content_hash:
            raise RequestPlaneError(
                f"lockstep admission divergence at coalesce counter {counter} ({origin}): "
                f"content hash {content_hash[:12]}... != existing {known[:12]}...; "
                "ranks are admitting different requests in the same slot"
            )
        return self._entries.get((counter, content_hash))

    def _attach(self, entry: _CoalesceEntry, identity: bytes | None, parent_id: str, *, direct: bool) -> None:
        entry.subscribers[(identity, parent_id)] = direct
        entry.seen_identities.add(identity)
        for suffix in entry.suffixes:
            self._subscriber_children[(identity, parent_id + suffix)] = (entry, suffix, parent_id)

    def _detach(self, entry: _CoalesceEntry, identity: bytes | None, parent_id: str) -> None:
        entry.subscribers.pop((identity, parent_id), None)
        for suffix in entry.suffixes:
            self._subscriber_children.pop((identity, parent_id + suffix), None)

    def _retire_entry(self, entry: _CoalesceEntry) -> None:
        self._entries.pop(entry.key, None)
        if self._by_counter.get(entry.key[0]) == entry.key[1]:
            self._by_counter.pop(entry.key[0], None)
        for suffix in entry.suffixes:
            self._scheduled_children.pop(entry.scheduled_parent + suffix, None)
        for key in [k for k, v in self._subscriber_children.items() if v[0] is entry]:
            self._subscriber_children.pop(key, None)
        self._refresh_needs_tee()

    def _retire_parent(self, owner_parent: str) -> None:
        for child_id in list(self._children.get(owner_parent, ())):
            self._retire(child_id)
        self._retire(owner_parent)

    def _refresh_needs_tee(self) -> None:
        self.needs_tee = bool(self._owner_to_origin or self._entries)

    def _sweep_retention(self) -> None:
        now = time.monotonic()
        with self._lock:
            for entry in list(self._entries.values()):
                if entry.finished_at is not None and (
                    len(entry.seen_identities) >= self._world_size or now - entry.finished_at > self._retention_s
                ):
                    self._retire_entry(entry)

    def _rekey_requests(self, requests: list[AdmissionRecord], old_parent: str, new_parent: str) -> list[str]:
        suffixes: list[str] = []
        for req in requests:
            suffix = req.request_id[len(old_parent) :]
            suffixes.append(suffix)
            req.request_id = new_parent + suffix
            if req.parent_request_id is not None:
                req.parent_request_id = new_parent
            req.arrival_time = self._next_arrival_stamp()
        return suffixes

    def _handle_admit(self, identity: bytes, admit: wire.Admit, payload: bytes | None) -> None:
        try:
            if payload is None:
                raise RequestPlaneError("Admit carried no request payload")
            requests: list[AdmissionRecord] = wire.decode_payload(payload)
            origin_parent = admit.request_id
            if admit.n_samples <= 0 or not requests:
                raise RequestPlaneError(
                    f"Admit for {origin_parent!r} must include at least one sample (n_samples={admit.n_samples})"
                )
            if admit.n_samples != len(requests):
                raise RequestPlaneError(
                    f"Admit for {origin_parent!r} declared n_samples={admit.n_samples} but carried {len(requests)} request(s)"
                )
            for req in requests:
                if not req.request_id.startswith(origin_parent):
                    raise RequestPlaneError(f"request id {req.request_id!r} does not extend parent {origin_parent!r}")
            self.stats["remote_admits"] += 1
            if admit.coalescable:
                ack, ack_payload = self._admit_remote_coalescable(identity, admit, requests)
            else:
                self._admit_remote_distinct(identity, admit, requests)
                ack, ack_payload = wire.AdmitAck(request_id=origin_parent, ok=True), None
        except Exception as exc:
            logger.exception("Request plane: remote admission failed for %r", admit.request_id)
            self._coordinator.send_to_peer(
                identity, wire.AdmitAck(request_id=admit.request_id, ok=False, error=str(exc))
            )
            return
        self._coordinator.send_to_peer(identity, ack, ack_payload)

    def _admit_remote_distinct(self, identity: bytes, admit: wire.Admit, requests: list[AdmissionRecord]) -> None:
        origin_parent = admit.request_id
        hash8 = (admit.content_hash or "00000000")[:8]
        ident_tag = identity.hex() if admit.origin_rank < 0 else f"{zlib.crc32(identity) & 0xFFFF:04x}"
        owner_parent = f"r{admit.origin_rank}i{ident_tag}c{admit.origin_counter}-{hash8}"
        suffixes = self._rekey_requests(requests, origin_parent, owner_parent)
        with self._lock:
            child_ids: set[str] = set()
            for req, suffix in zip(requests, suffixes, strict=True):
                origin_id = origin_parent + suffix
                self._owner_to_origin[req.request_id] = (identity, origin_id)
                self._origin_to_owner[(identity, origin_id)] = req.request_id
                self._owner_child_to_parent[req.request_id] = owner_parent
                child_ids.add(req.request_id)
            self._origin_to_owner[(identity, origin_parent)] = owner_parent
            self._parents[owner_parent], self._children[owner_parent], self.needs_tee = (
                (identity, origin_parent),
                child_ids,
                True,
            )
        try:
            self._scheduler_submit(requests)
        except Exception:
            with self._lock:
                self._retire_parent(owner_parent)
            raise

    def _admit_remote_coalescable(
        self, identity: bytes, admit: wire.Admit, requests: list[AdmissionRecord]
    ) -> tuple[wire.AdmitAck, bytes | None]:
        origin_parent, key = admit.request_id, (admit.coalesce_counter, admit.content_hash)
        to_schedule, ack_payload, already_finished = None, None, False
        with self._lock:
            entry = self._lookup_entry(key[0], key[1], origin=f"rank identity {identity!r}")
            if entry is None:
                scheduled_parent = f"q{admit.coalesce_counter:010d}-{(admit.content_hash or '00000000')[:8]}"
                suffixes = self._rekey_requests(requests, origin_parent, scheduled_parent)
                entry = self._register_scheduled_entry_locked(
                    key, scheduled_parent, suffixes, identity=identity, parent_id=origin_parent, local_direct=False
                )
                to_schedule = requests
            else:
                outputs, finished = self._attach_replay_locked(entry, identity, origin_parent)
                if outputs or finished:
                    ack_payload = wire.encode_payload((outputs, finished))
                already_finished = entry.all_finished
        if to_schedule is not None:
            try:
                self._scheduler_submit(to_schedule)
            except Exception:
                with self._lock:
                    self._retire_entry(entry)
                raise
        return wire.AdmitAck(request_id=origin_parent, ok=True, already_finished=already_finished), ack_payload

    def _abort_all(self, scheduled_aborts: list[str], *, context: str) -> None:
        for sid in scheduled_aborts:
            try:
                self._abort_request(sid)
            except Exception:
                logger.exception("Request plane: %s failed for %r", context, sid)

    def _handle_abort(self, identity: bytes, message: wire.AbortReq) -> None:
        with self._lock:
            if (owner_id := self._origin_to_owner.get((identity, message.request_id))) is not None:
                self._retire_parent(owner_id)
                scheduled_aborts = [owner_id]
            else:
                scheduled_aborts, _ = self._abort_coalesced_locked(identity, message.request_id)
        self._abort_all(scheduled_aborts, context="remote abort")

    def _handle_stop_hit(self, identity: bytes, message: wire.StopHit) -> None:
        mapped: dict[str, str] = {}
        coalesced_finished: list[str] = []
        with self._lock:
            for origin_id, stop_string in message.hits.items():
                if (owner_id := self._origin_to_owner.get((identity, origin_id))) is not None:
                    mapped[owner_id] = stop_string
                    self._retire(owner_id)
                elif (sub := self._subscriber_children.get((identity, origin_id))) is not None:
                    scheduled_id = sub[0].scheduled_parent + sub[1]
                    mapped[scheduled_id] = stop_string
                    coalesced_finished.append(scheduled_id)
        if mapped:
            self._apply_stop_strings(mapped)
        if coalesced_finished:
            self._handle_coalesced_finished(identity, coalesced_finished)

    def _handle_client_evicted(self, identity: bytes) -> None:
        scheduled_aborts: list[str] = []
        with self._lock:
            self._peer_out_seq.pop(identity, None)
            for owner_parent in [p for p, (ident, _) in list(self._parents.items()) if ident == identity]:
                self._retire_parent(owner_parent)
                scheduled_aborts.append(owner_parent)
            for owner_id in [oid for oid, (ident, _) in list(self._owner_to_origin.items()) if ident == identity]:
                self._retire(owner_id)
                scheduled_aborts.append(owner_id)
            for parent_id in {
                pid for (ident, _), (_, _, pid) in list(self._subscriber_children.items()) if ident == identity
            }:
                scheduled_aborts.extend(self._abort_coalesced_locked(identity, parent_id)[0])
        self._abort_all(scheduled_aborts, context="client-eviction abort")

    def _flush_remote(self, per_origin: dict[bytes, tuple[list[EngineCoreOutput], set[str]]]) -> None:
        for identity, (outputs, finished) in per_origin.items():
            with self._lock:
                self._out_seq += 1
                seq = self._peer_out_seq.get(identity, 0) + 1
                self._peer_out_seq[identity] = seq
            self._coordinator.send_to_peer(
                identity, wire.OutputUpdate(seq=seq), wire.encode_payload((outputs, finished or None))
            )

    def _fan_subscribers(
        self,
        entry: _CoalesceEntry,
        suffix: str,
        *,
        per_origin: dict[bytes, tuple[list[EngineCoreOutput], set[str]]],
        engine_output: EngineCoreOutput | None = None,
        local_outputs: list[EngineCoreOutput] | None = None,
        local_finished: set[str] | None = None,
        skip_identity: bytes | None = None,
        skip_set: bool = False,
    ) -> None:
        for (identity, parent_id), direct in entry.subscribers.items():
            if direct or (skip_set and identity == skip_identity):
                continue
            sub_id = parent_id + suffix
            if (identity, sub_id) not in self._subscriber_children:
                continue
            if engine_output is not None:
                renamed = _rename_output(engine_output, sub_id)
                if identity is _LOCAL:
                    assert local_outputs is not None
                    local_outputs.append(renamed)
                else:
                    per_origin.setdefault(identity, ([], set()))[0].append(renamed)
            elif identity is _LOCAL:
                assert local_finished is not None
                local_finished.add(sub_id)
            else:
                per_origin.setdefault(identity, ([], set()))[1].add(sub_id)

    def _handle_coalesced_finished(self, source_identity: bytes | None, scheduled_ids: list[str]) -> None:
        if not scheduled_ids:
            return
        per_origin: dict[bytes, tuple[list[EngineCoreOutput], set[str]]] = {}
        local_finished: set[str] = set()
        retire: list[_CoalesceEntry] = []
        with self._lock:
            for sid in scheduled_ids:
                if (coalesced := self._scheduled_children.get(sid)) is None:
                    continue
                entry, suffix = coalesced
                if suffix in entry.finished_suffixes or suffix in entry.scheduler_finished:
                    continue
                self._mark_suffix_done(entry, suffix, entry.scheduler_finished)
                self._fan_subscribers(
                    entry,
                    suffix,
                    per_origin=per_origin,
                    local_finished=local_finished,
                    skip_identity=source_identity,
                    skip_set=True,
                )
                if entry.all_finished and len(entry.seen_identities) >= self._world_size:
                    retire.append(entry)
            if local_finished:
                self._submit_local_outputs(_wrap_outputs([], local_finished))
            for entry in retire:
                self._retire_entry(entry)
        self._flush_remote(per_origin)

    def _retire(self, owner_id: str) -> None:
        if (entry := self._owner_to_origin.pop(owner_id, None)) is not None:
            self._origin_to_owner.pop((entry[0], entry[1]), None)
        owner_parent = self._owner_child_to_parent.pop(owner_id, owner_id)
        if (children := self._children.get(owner_parent)) is not None:
            children.discard(owner_id)
            if not children:
                self._children.pop(owner_parent, None)
                if (parent_entry := self._parents.pop(owner_parent, None)) is not None:
                    self._origin_to_owner.pop((parent_entry[0], parent_entry[1]), None)
        self._refresh_needs_tee()

    def _fan_out(self, engine_outputs) -> None:
        if not engine_outputs:
            return
        per_origin: dict[bytes, tuple[list[EngineCoreOutput], set[str]]] = {}
        local_outputs: list[EngineCoreOutput] = []
        local_finished: set[str] = set()
        finished_owner_ids: list[str] = []
        with self._lock:
            for client_outputs in engine_outputs.values():
                for out in client_outputs.outputs:
                    sid = out.request_id
                    if (mapped := self._owner_to_origin.get(sid)) is not None:
                        per_origin.setdefault(mapped[0], ([], set()))[0].append(_rename_output(out, mapped[1]))
                        if out.finish_reason is not None:
                            finished_owner_ids.append(sid)
                    elif (coalesced := self._scheduled_children.get(sid)) is not None:
                        entry, suffix = coalesced
                        entry.log[suffix].append(out)
                        if out.finish_reason is not None:
                            self._mark_suffix_done(entry, suffix, entry.finished_suffixes)
                        self._fan_subscribers(
                            entry, suffix, per_origin=per_origin, engine_output=out, local_outputs=local_outputs
                        )
                for sid in client_outputs.finished_requests or ():
                    if (mapped := self._owner_to_origin.get(sid)) is not None:
                        per_origin.setdefault(mapped[0], ([], set()))[1].add(mapped[1])
                        finished_owner_ids.append(sid)
                    elif (coalesced := self._scheduled_children.get(sid)) is not None:
                        entry, suffix = coalesced
                        if suffix not in entry.finished_suffixes and suffix not in entry.scheduler_finished:
                            self._mark_suffix_done(entry, suffix, entry.scheduler_finished)
                            self._fan_subscribers(entry, suffix, per_origin=per_origin, local_finished=local_finished)
            for owner_id in finished_owner_ids:
                self._retire(owner_id)
            if local_outputs or local_finished:
                self._submit_local_outputs(_wrap_outputs(local_outputs, local_finished))
        self._flush_remote(per_origin)


class _PendingAdmit:
    __slots__ = ("ack", "event")

    def __init__(self) -> None:
        self.event, self.ack = threading.Event(), None


class OriginRequestPlane:
    """Non-leader request plane: forwards admissions upstream and applies inbound deltas locally."""

    owns_scheduling = False

    def __init__(
        self,
        *,
        coordinator: ZmqWorkerCoordinator,
        submit_outputs: typing.Callable[[dict[int, EngineCoreOutputs]], None],
        alive: typing.Callable[[], bool],
        rank: int,
        admit_timeout_s: float = 120.0,
        info: typing.Callable[..., None],
    ) -> None:
        self._coordinator, self._submit_outputs, self._alive = coordinator, submit_outputs, alive
        self._rank, self._admit_timeout_s, self._info = int(rank), float(admit_timeout_s), info
        self._lock = threading.Lock()
        self._counter, self._coalesce_counter = itertools.count(1), itertools.count(1)
        self._pending: dict[str, _PendingAdmit] = {}
        self._remote_ids: set[str] = set()
        self._live_children: dict[str, int] = {}
        self._child_to_parent: dict[str, str] = {}
        self._last_output_seq = self.seq_gaps = 0
        coordinator.set_plane_handler(self._handle_inbound)

    def reset(self) -> None:
        """Fail pending admissions and clear origin-side counters and tracking maps."""
        self.fail_pending("request plane reset")
        with self._lock:
            self._counter, self._coalesce_counter = itertools.count(1), itertools.count(1)
            for tbl in (self._pending, self._remote_ids, self._live_children, self._child_to_parent):
                tbl.clear()
            self._last_output_seq = self.seq_gaps = 0

    def submit_remote(self, scheduler_requests: list[AdmissionRecord]) -> None:
        """Forward admission records to the owner and block until all ``AdmitAck``s arrive."""
        from ..engine.admission import compute_admission_key

        if not self._alive():
            raise RequestPlaneError("request plane is down: the worker replay loop is not running")
        pending: list[tuple[str, _PendingAdmit]] = []
        try:
            for parent_id, requests in _group_by_parent(scheduler_requests):
                coalescable = _is_coalescable_id(parent_id)
                content_hash = compute_admission_key(
                    requests[0].prompt_token_ids,
                    requests[0].sampling_params,
                    len(requests),
                    salt="" if coalescable else parent_id,
                )
                slot = _PendingAdmit()
                with self._lock:
                    self._pending[parent_id] = slot
                    self._remote_ids.add(parent_id)
                    self._live_children[parent_id] = len(requests)
                    for req in requests:
                        self._remote_ids.add(req.request_id)
                        self._child_to_parent[req.request_id] = parent_id
                    coalesce_counter = next(self._coalesce_counter) if coalescable else 0
                pending.append((parent_id, slot))
                self._coordinator.send_to_leader(
                    wire.Admit(
                        request_id=parent_id,
                        origin_rank=self._rank,
                        origin_counter=next(self._counter),
                        content_hash=content_hash,
                        coalescable=coalescable,
                        coalesce_counter=coalesce_counter,
                        n_samples=len(requests),
                    ),
                    wire.encode_payload(requests),
                )
            for parent_id, slot in pending:
                if not slot.event.wait(self._admit_timeout_s):
                    raise RequestPlaneError(
                        f"owner did not acknowledge admission of {parent_id!r} within {self._admit_timeout_s}s"
                    )
                if slot.ack is None or not slot.ack.ok:
                    raise RequestPlaneError(
                        f"owner rejected admission of {parent_id!r}: {slot.ack.error if slot.ack else 'no ack recorded'}"
                    )
        except BaseException:
            for parent_id, _ in pending:
                try:
                    self._coordinator.send_to_leader(wire.AbortReq(request_id=parent_id))
                except Exception:
                    logger.exception("Failed to cancel rolled-back remote admission %r", parent_id)
                finally:
                    self._forget(parent_id)
            raise

    def _forget(self, parent_id: str) -> None:
        with self._lock:
            self._pending.pop(parent_id, None)
            self._live_children.pop(parent_id, None)
            self._remote_ids.discard(parent_id)
            for child_id, parent in list(self._child_to_parent.items()):
                if parent == parent_id:
                    self._child_to_parent.pop(child_id, None)
                    self._remote_ids.discard(child_id)

    def is_remote(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._remote_ids

    def notify_abort(self, request_id: str) -> bool:
        """Forward an abort upstream if ``request_id`` is remotely owned and retire local state."""
        with self._lock:
            if request_id not in self._remote_ids:
                return False
            is_parent = request_id in self._live_children
        self._coordinator.send_to_leader(wire.AbortReq(request_id=request_id))
        if is_parent:
            self._forget(request_id)
        else:
            self._retire_origin_ids((request_id,))
        return True

    def forward_stop_hits(self, stop_string_finishes: dict[str, str]) -> dict[str, str]:
        """Forward remotely-owned stop-string hits upstream and return the local remainder."""
        with self._lock:
            remote = {rid: s for rid, s in stop_string_finishes.items() if rid in self._remote_ids}
        if remote:
            self._coordinator.send_to_leader(wire.StopHit(hits=remote))
            self._retire_origin_ids(remote.keys())
        return {rid: s for rid, s in stop_string_finishes.items() if rid not in remote}

    def fail_pending(self, reason: str) -> None:
        """Wake every blocked admission with a synthetic NACK."""
        with self._lock:
            pending = list(self._pending.items())
            self._pending.clear()
        if pending:
            self._info("Request plane (origin): failing %d pending admission(s): %s", len(pending), reason)
        for parent_id, slot in pending:
            slot.ack = wire.AdmitAck(request_id=parent_id, ok=False, error=reason)
            slot.event.set()

    def _apply_payload(self, payload: bytes) -> None:
        outputs, finished = wire.decode_payload(payload)
        done_ids = [out.request_id for out in outputs if out.finish_reason is not None]
        if finished:
            done_ids.extend(finished)
        if done_ids:
            self._retire_origin_ids(done_ids)
        self._submit_outputs(_wrap_outputs(outputs, finished))

    def _handle_inbound(self, message: wire.WireMessage, payload: bytes | None) -> None:
        if isinstance(message, wire.AdmitAck):
            with self._lock:
                slot = self._pending.pop(message.request_id, None)
            if slot is None:
                return
            try:
                if message.ok and payload is not None:
                    self._apply_payload(payload)
                slot.ack = message
            except Exception as exc:
                logger.exception("Request plane: failed to apply AdmitAck payload for %r", message.request_id)
                slot.ack = wire.AdmitAck(
                    request_id=message.request_id,
                    ok=False,
                    error=f"failed to decode/apply AdmitAck replay payload: {exc}",
                )
            finally:
                slot.event.set()
            return
        if isinstance(message, wire.OutputUpdate):
            if message.seq > 0:
                with self._lock:
                    if self._last_output_seq > 0 and message.seq != self._last_output_seq + 1:
                        self.seq_gaps += 1
                        logger.error(
                            "Request plane: OutputUpdate seq gap detected (expected %d, got %d)",
                            self._last_output_seq + 1,
                            message.seq,
                        )
                    self._last_output_seq = message.seq
            if payload is not None:
                self._apply_payload(payload)
            return
        logger.warning("Request plane: origin ignoring unexpected %s", type(message).__name__)

    def _retire_origin_ids(self, request_ids: typing.Iterable[str]) -> None:
        with self._lock:
            for request_id in request_ids:
                if request_id not in self._remote_ids:
                    continue
                self._remote_ids.discard(request_id)
                parent_id = self._child_to_parent.pop(request_id, request_id)
                if (live := self._live_children.get(parent_id)) is not None:
                    if live <= 1:
                        self._live_children.pop(parent_id, None)
                        self._remote_ids.discard(parent_id)
                    else:
                        self._live_children[parent_id] = live - 1


def create_request_plane(
    coordinator,
    *,
    submit_outputs,
    scheduler_submit,
    abort_request,
    apply_stop_strings,
    next_arrival_stamp,
    alive,
    admit_timeout_s: float,
    info,
) -> OwnerRequestPlane | OriginRequestPlane | None:
    """Create the owner or origin request plane matching ``coordinator``, or ``None``."""
    from .zmq_coordinator import ZmqLeaderCoordinator, ZmqWorkerCoordinator

    if isinstance(coordinator, ZmqLeaderCoordinator):
        return OwnerRequestPlane(
            coordinator=coordinator,
            scheduler_submit=scheduler_submit,
            abort_request=abort_request,
            apply_stop_strings=apply_stop_strings,
            submit_local_outputs=submit_outputs,
            next_arrival_stamp=next_arrival_stamp,
            info=info,
        )
    if isinstance(coordinator, ZmqWorkerCoordinator):
        return OriginRequestPlane(
            coordinator=coordinator,
            submit_outputs=submit_outputs,
            alive=alive,
            rank=coordinator.rank,
            admit_timeout_s=admit_timeout_s,
            info=info,
        )
    return None
