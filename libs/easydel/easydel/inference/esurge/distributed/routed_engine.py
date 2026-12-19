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

"""Data-parallel prefix-affinity + JSQ router over independent eSurge replicas."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import inspect
import mmap
import os
import struct
import threading
import time
import typing
import weakref
from collections import OrderedDict

from ..logger import logger
from ._zmq import normalize_prompts_and_ids, normalize_single_prompt
from .request_plane import RequestPlaneError

if typing.TYPE_CHECKING:
    from easydel.inference.sampling_params import SamplingParams

    from ..esurge_engine import RequestOutput

_DEFAULT_BLOCK_CHARS = 512
_MAX_BLOCKS_PER_PROMPT = 32
_SHARED_MAX_MEMBERS = 64
_SHARED_HEADER_BYTES = 8
_SHARED_COUNTS_BYTES = _SHARED_MAX_MEMBERS * 4
_SHARED_ROW_BYTES = _SHARED_HEADER_BYTES + _SHARED_COUNTS_BYTES
_HAS_PROC_SELF_STAT = os.path.exists("/proc/self/stat")
_PID_ALIVE_TTL_S = 0.25


def _validate_member_id(member_id: int, used_ids: set[int]) -> int:
    mid = int(member_id)
    if mid < 0:
        raise ValueError(f"member_id must be >= 0, got {member_id}")
    if mid in used_ids:
        raise ValueError(f"duplicate member_id: {mid}")
    return mid


def _allocate_shared_file(fd: int, size: int) -> None:
    if os.fstat(fd).st_size >= size:
        return
    if (fallocate := getattr(os, "posix_fallocate", None)) is not None:
        try:
            fallocate(fd, 0, size)
            return
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                raise
    if os.fstat(fd).st_size < size:
        os.ftruncate(fd, size)


def _clear_shared_row_buf(buf: mmap.mmap, front_index: int, *, expected_pid: int | None = None) -> bool:
    row_off = front_index * _SHARED_ROW_BYTES
    if expected_pid is not None and struct.unpack_from("<q", buf, row_off)[0] != int(expected_pid):
        return False
    struct.pack_into("<q", buf, row_off, 0)
    off = row_off + _SHARED_HEADER_BYTES
    buf[off : off + _SHARED_COUNTS_BYTES] = b"\x00" * _SHARED_COUNTS_BYTES
    return True


def _close_shared_buf(buf: mmap.mmap, front_index: int, owner_pid: int | None = None) -> None:
    try:
        if not buf.closed:
            _clear_shared_row_buf(buf, front_index, expected_pid=owner_pid)
            buf.close()
    except Exception:
        logger.debug("Shared inflight table cleanup failed", exc_info=True)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if _HAS_PROC_SELF_STAT:
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                stat = fh.read()
            if (rp := stat.rfind(b")")) != -1 and stat[rp + 1 :].lstrip()[:1] in (b"Z", b"X", b"x"):
                return False
        except FileNotFoundError:
            return False
        except OSError:
            pass
    return True


def clear_shared_inflight_row(
    shared_inflight_dir: str | os.PathLike[str] | None,
    front_index: int,
    front_count: int,
    *,
    expected_pid: int | None = None,
) -> bool:
    """Zero one front's row in ``router_inflight.bin`` (optionally guarded by ``expected_pid``)."""
    shared_dir = "" if shared_inflight_dir is None else os.fspath(shared_inflight_dir).strip()
    idx, count = int(front_index), max(1, int(front_count))
    if not shared_dir or count <= 1 or not (0 <= idx < count):
        return False
    size = count * _SHARED_ROW_BYTES
    try:
        fd = os.open(os.path.join(shared_dir, "router_inflight.bin"), os.O_RDWR)
    except OSError:
        return False
    try:
        if os.fstat(fd).st_size < size:
            return False
        with mmap.mmap(fd, size) as buf:
            return _clear_shared_row_buf(buf, idx, expected_pid=expected_pid)
    except (OSError, ValueError):
        return False
    finally:
        os.close(fd)


class PrefixAffinityMap:
    """LRU map from block-aligned prompt-prefix hashes to member index."""

    def __init__(self, *, block_chars: int = _DEFAULT_BLOCK_CHARS, capacity: int = 16384) -> None:
        self._block_chars, self._capacity = max(1, int(block_chars)), int(capacity)
        self._lock, self._map = threading.Lock(), OrderedDict()

    def _prefix_hashes(self, prompt: str) -> list[str]:
        hashes, hasher = [], hashlib.sha256()
        for start in range(0, min(len(prompt), self._block_chars * _MAX_BLOCKS_PER_PROMPT), self._block_chars):
            block = prompt[start : start + self._block_chars]
            if len(block) < self._block_chars and start > 0:
                break
            hasher.update(block.encode())
            hashes.append(hasher.hexdigest()[:24])
        return hashes

    def record(self, prompt: str, member_index: int) -> None:
        with self._lock:
            for h in self._prefix_hashes(prompt):
                self._map.pop(h, None)
                self._map[h] = member_index
            while len(self._map) > self._capacity:
                self._map.popitem(last=False)

    def lookup(self, prompt: str) -> tuple[int | None, int]:
        best, matched = None, 0
        with self._lock:
            for depth, h in enumerate(self._prefix_hashes(prompt), start=1):
                if (member := self._map.get(h)) is None:
                    break
                best, matched = member, depth
        return best, matched

    def drop_member(self, member_index: int) -> None:
        with self._lock:
            for k in [k for k, v in self._map.items() if v == member_index]:
                self._map.pop(k, None)


class _SlotCounter:
    __slots__ = ("active", "count", "member_id")

    def __init__(self, member_id: int = 0) -> None:
        self.count, self.member_id, self.active = 0, int(member_id), True


class _ReleasedIterator:
    """Iterator wrapper releasing a router in-flight slot on exhaustion, close, or GC."""

    def __init__(self, iterator: typing.Iterator, release: typing.Callable[[], None]) -> None:
        self._iterator, self._release, self._closed = iterator, release, False

    def __iter__(self) -> _ReleasedIterator:
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if (inner_close := getattr(self._iterator, "close", None)) is not None:
                inner_close()
        finally:
            self._release()

    def __enter__(self) -> _ReleasedIterator:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def _member_alive(member) -> bool:
    alive = getattr(member, "alive", None)
    return True if alive is None else bool(alive)


def _member_pending_prefill_tokens(member) -> int:
    if (remote := getattr(member, "pending_prefill_tokens", None)) is not None:
        return int(remote)
    if (core := getattr(member, "core", None)) is None:
        return 0
    try:
        return int(core.pending_prefill_tokens)
    except Exception:
        return 0


class RoutedEngine:
    """Prefix-affinity + join-shortest-queue router over engine-shaped members."""

    def __init__(
        self,
        members: list,
        *,
        affinity_block_chars: int | None = None,
        affinity_max_imbalance: int = 4,
        planned_members: int | None = None,
        tie_breaker_offset: int = 0,
        shared_inflight_dir: str | os.PathLike[str] | None = None,
        front_index: int = 0,
        front_count: int = 1,
        member_ids: typing.Sequence[int] | None = None,
    ) -> None:
        if not members:
            raise ValueError("RoutedEngine needs at least one member")
        if int(affinity_max_imbalance) < 0:
            raise ValueError(f"affinity_max_imbalance must be >= 0, got {affinity_max_imbalance}")
        if planned_members is not None and int(planned_members) < len(members):
            raise ValueError(f"planned_members={planned_members} is below the {len(members)} members given")
        self.members = list(members)
        if member_ids is None:
            resolved_ids = list(range(len(self.members)))
        else:
            if len(member_ids) != len(self.members):
                raise ValueError(
                    f"member_ids length ({len(member_ids)}) must match members length ({len(self.members)})"
                )
            seen: set[int] = set()
            resolved_ids = []
            for raw_id in member_ids:
                mid = _validate_member_id(raw_id, seen)
                seen.add(mid)
                resolved_ids.append(mid)
        self.planned_members = None if planned_members is None else int(planned_members)
        self.affinity_max_imbalance, self._tie_breaker_offset = int(affinity_max_imbalance), int(tie_breaker_offset)
        self._front_index, self._front_count = int(front_index), max(1, int(front_count))
        self._shared_buf = self._shared_owner_pid = self._shared_finalizer = None
        self._pid_alive_cache: dict[int, tuple[bool, float]] = {}
        self._warned_shared_overflow = False
        self._init_shared_table(shared_inflight_dir)
        if affinity_block_chars is None:
            page_size = next((int(getattr(m, "page_size", 0) or 0) for m in self.members), 0)
            affinity_block_chars = page_size * 4 if page_size > 0 else _DEFAULT_BLOCK_CHARS
        self.affinity, self._route_lock = PrefixAffinityMap(block_chars=affinity_block_chars), threading.Lock()
        self._slot_counters = [_SlotCounter(member_id=mid) for mid in resolved_ids]
        for mid in resolved_ids:
            self._warn_shared_overflow_locked(mid)

    def _init_shared_table(self, shared_inflight_dir: str | os.PathLike[str] | None) -> None:
        shared_dir = "" if shared_inflight_dir is None else os.fspath(shared_inflight_dir).strip()
        if not shared_dir or self._front_count <= 1:
            return
        if not (0 <= self._front_index < self._front_count):
            logger.warning(
                "RoutedEngine front_index=%d is outside [0, %d); disabling shared inflight table",
                self._front_index,
                self._front_count,
            )
            return
        try:
            os.makedirs(shared_dir, exist_ok=True)
            size = self._front_count * _SHARED_ROW_BYTES
            fd = os.open(os.path.join(shared_dir, "router_inflight.bin"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                _allocate_shared_file(fd, size)
                self._shared_buf = mmap.mmap(fd, size)
            finally:
                os.close(fd)
            pid = os.getpid()
            _clear_shared_row_buf(self._shared_buf, self._front_index)
            struct.pack_into("<q", self._shared_buf, self._front_index * _SHARED_ROW_BYTES, pid)
            self._shared_owner_pid = pid
            self._shared_finalizer = weakref.finalize(self, _close_shared_buf, self._shared_buf, self._front_index, pid)
        except (OSError, ValueError):
            logger.debug("Could not open shared router inflight table; falling back to local counts", exc_info=True)
            if self._shared_buf is not None:
                _close_shared_buf(self._shared_buf, self._front_index, self._shared_owner_pid)
            self._shared_buf = self._shared_owner_pid = self._shared_finalizer = None

    def _warn_shared_overflow_locked(self, member_id: int) -> None:
        if self._shared_buf is not None and member_id >= _SHARED_MAX_MEMBERS and not self._warned_shared_overflow:
            self._warned_shared_overflow = True
            logger.warning(
                "RoutedEngine member_id=%d exceeds shared inflight table capacity (%d); "
                "falling back to router-local counts while out-of-range members are live",
                member_id,
                _SHARED_MAX_MEMBERS,
            )

    def _write_shared_member_locked(self, member_id: int) -> None:
        if self._shared_buf is None or not (0 <= member_id < _SHARED_MAX_MEMBERS):
            return
        total = sum(c.count for c in self._slot_counters if c.member_id == member_id)
        struct.pack_into(
            "<i", self._shared_buf, self._front_index * _SHARED_ROW_BYTES + _SHARED_HEADER_BYTES + member_id * 4, total
        )

    def _sync_shared_locked(self, counter: _SlotCounter) -> None:
        if counter.active:
            self._write_shared_member_locked(counter.member_id)

    def _is_peer_pid_alive_locked(self, owner_pid: int, *, now: float) -> bool:
        if (cached := self._pid_alive_cache.get(owner_pid)) is not None and now - cached[1] < _PID_ALIVE_TTL_S:
            return cached[0]
        alive = _is_pid_alive(owner_pid)
        if len(self._pid_alive_cache) >= max(32, self._front_count * 4):
            self._pid_alive_cache.clear()
        self._pid_alive_cache[owner_pid] = (alive, now)
        return alive

    def _total_inflight_locked(self, slot: int, *, now: float | None = None) -> int:
        counter, buf = self._slot_counters[slot], self._shared_buf
        mid = counter.member_id
        if buf is None or not (0 <= mid < _SHARED_MAX_MEMBERS):
            return counter.count
        total = sum(c.count for c in self._slot_counters if c.member_id == mid)
        check_now = time.monotonic() if now is None else now
        for f in range(self._front_count):
            if f == self._front_index:
                continue
            row_off = f * _SHARED_ROW_BYTES
            owner_pid = struct.unpack_from("<q", buf, row_off)[0]
            if owner_pid <= 0:
                continue
            val = struct.unpack_from("<i", buf, row_off + _SHARED_HEADER_BYTES + mid * 4)[0]
            if val > 0 and self._is_peer_pid_alive_locked(owner_pid, now=check_now):
                total += val
        return total

    def set_member_id(self, slot: int, member_id: int) -> None:
        """Bind a member slot to its canonical replica index for cross-front accounting."""
        if int(member_id) < 0:
            raise ValueError(f"member_id must be >= 0, got {member_id}")
        with self._route_lock:
            counter = self._slot_counters[slot]
            old_id = counter.member_id
            if old_id == int(member_id):
                return
            mid = _validate_member_id(member_id, {c.member_id for i, c in enumerate(self._slot_counters) if i != slot})
            counter.member_id = mid
            self._warn_shared_overflow_locked(mid)
            self._write_shared_member_locked(old_id)
            self._write_shared_member_locked(mid)

    @property
    def _inflight(self) -> list[int]:
        with self._route_lock:
            return [c.count for c in self._slot_counters]

    def add_member(self, member, *, member_id: int | None = None) -> int:
        """Attach a late-arriving member and return its slot index."""
        with self._route_lock:
            slot = len(self.members)
            used = {c.member_id for c in self._slot_counters}
            mid = (
                (slot if slot not in used else next(i for i in range(slot + 1) if i not in used))
                if member_id is None
                else _validate_member_id(member_id, used)
            )
            counter = _SlotCounter(member_id=mid)
            self._slot_counters.append(counter)
            self.members.append(member)
            self._warn_shared_overflow_locked(mid)
            self._sync_shared_locked(counter)
            return slot

    def replace_member(self, index: int, member) -> None:
        """Swap a fresh member into a dead member's slot with a reset counter."""
        with self._route_lock:
            old_counter = self._slot_counters[index]
            old_counter.active = False
            self.members[index] = member
            self._slot_counters[index] = counter = _SlotCounter(member_id=old_counter.member_id)
            self._sync_shared_locked(counter)
        self.affinity.drop_member(index)

    def _pick_member_locked(self, pinned: int | None) -> tuple[int | None, list[int]]:
        alive, dead = [], []
        for i, m in enumerate(self.members):
            (alive if _member_alive(m) else dead).append(i)
        if not alive:
            return None, dead
        use_shared = self._shared_buf is not None and all(
            0 <= self._slot_counters[i].member_id < _SHARED_MAX_MEMBERS for i in alive
        )
        now = time.monotonic() if use_shared else 0.0
        loads = {
            i: (self._total_inflight_locked(i, now=now) if use_shared else self._slot_counters[i].count) for i in alive
        }
        if pinned is not None and pinned in alive and loads[pinned] - min(loads.values()) <= self.affinity_max_imbalance:
            return pinned, dead
        span = max(
            1, self.planned_members or 0, len(self.members), max(self._slot_counters[i].member_id for i in alive) + 1
        )
        chosen = min(
            alive,
            key=lambda i: (
                loads[i],
                _member_pending_prefill_tokens(self.members[i]),
                (self._slot_counters[i].member_id - self._tie_breaker_offset) % span,
                self._slot_counters[i].member_id,
            ),
        )
        return chosen, dead

    def _release_counter(self, counter: _SlotCounter) -> None:
        with self._route_lock:
            counter.count = max(0, counter.count - 1)
            self._sync_shared_locked(counter)

    def _pick_live_slot(self, prompt: str, *, acquire: bool) -> tuple[int, typing.Any, _SlotCounter | None]:
        pinned, _depth = self.affinity.lookup(prompt)
        member = counter = None
        with self._route_lock:
            idx, dead = self._pick_member_locked(pinned)
            if idx is not None and acquire:
                member, counter = self.members[idx], self._slot_counters[idx]
                counter.count += 1
                self._sync_shared_locked(counter)
        for i in dead:
            self.affinity.drop_member(i)
        if idx is None:
            raise RequestPlaneError("no live replica: every routed engine member is down")
        if acquire:
            self.affinity.record(prompt, idx)
        return idx, member, counter

    def _select_and_acquire(self, prompt: str) -> tuple[int, typing.Any, _SlotCounter]:
        idx, member, counter = self._pick_live_slot(prompt, acquire=True)
        assert counter is not None
        return idx, member, counter

    def select_member(self, prompt: str) -> int:
        """Pick the member index for ``prompt`` via bounded prefix affinity then JSQ."""
        return self._pick_live_slot(prompt, acquire=False)[0]

    def _sum_live_attr(self, attr: str) -> int:
        with self._route_lock:
            members = list(self.members)
        return sum(int(getattr(m, attr, 0)) for m in members if _member_alive(m))

    @property
    def esurge_name(self) -> str:
        return str(getattr(self.members[0], "esurge_name", "routed-esurge"))

    @property
    def max_model_len(self) -> int:
        return min(int(m.max_model_len) for m in self.members)

    @property
    def max_num_seqs(self) -> int:
        attached = sum(int(m.max_num_seqs) for m in self.members)
        if self.planned_members is None or len(self.members) >= self.planned_members:
            return attached
        return max(attached, max(int(m.max_num_seqs) for m in self.members) * self.planned_members)

    @property
    def tokenizer(self):
        return self.members[0].tokenizer

    @property
    def num_pending_requests(self) -> int:
        return self._sum_live_attr("num_pending_requests")

    @property
    def num_running_requests(self) -> int:
        return self._sum_live_attr("num_running_requests")

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | list[str] | None = None,
        use_tqdm: bool = False,
        tool_parser_request: typing.Any | None = None,
    ) -> list[RequestOutput]:
        """Route each prompt to its member and gather finished outputs in order."""
        prompt_list, request_ids = normalize_prompts_and_ids(prompts, request_id)
        provided = [rid for rid in request_ids if rid is not None]
        if provided and len(provided) != len(request_ids):
            raise ValueError("Mix of explicit and auto request ids in one routed batch is unsupported")

        by_counter: dict[int, tuple[typing.Any, _SlotCounter, list[int]]] = {}
        acquired: list[_SlotCounter] = []
        try:
            for pos, prompt in enumerate(prompt_list):
                _idx, member, counter = self._select_and_acquire(prompt)
                acquired.append(counter)
                by_counter.setdefault(id(counter), (member, counter, []))[2].append(pos)
        except BaseException:
            for counter in acquired:
                self._release_counter(counter)
            raise

        results: list[RequestOutput | None] = [None] * len(prompt_list)
        errors: list[Exception] = []
        groups = list(by_counter.values())

        def _run(member, counter: _SlotCounter, positions: list[int]) -> None:
            try:
                explicit = [rid for p in positions if (rid := request_ids[p]) is not None]
                kw = {"request_id": explicit if len(explicit) > 1 else explicit[0]} if explicit else {}
                outputs = member.generate(
                    [prompt_list[p] for p in positions],
                    sampling_params=sampling_params,
                    use_tqdm=use_tqdm,
                    tool_parser_request=tool_parser_request,
                    **kw,
                )
                for pos, out in zip(positions, outputs, strict=True):
                    results[pos] = out
            except Exception as exc:
                errors.append(exc)
            finally:
                for _ in positions:
                    self._release_counter(counter)

        if len(groups) == 1:
            _run(*groups[0])
        else:
            threads: list[threading.Thread] = []
            try:
                for group in groups:
                    t = threading.Thread(target=_run, args=group, daemon=True)
                    t.start()
                    threads.append(t)
            except BaseException:
                for _m, counter, positions in groups[len(threads) :]:
                    for _ in positions:
                        self._release_counter(counter)
                for t in threads:
                    t.join()
                raise
            for t in threads:
                t.join()
        if errors:
            raise errors[0]
        return typing.cast("list[RequestOutput]", results)

    def stream(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        tool_parser_request: typing.Any | None = None,
    ) -> typing.Iterator[RequestOutput]:
        """Route one streaming request to its member and relay incremental outputs."""
        prompt = normalize_single_prompt(prompts)
        _idx, member, counter = self._select_and_acquire(prompt)
        try:
            yield from member.stream(
                prompt, sampling_params=sampling_params, request_id=request_id, tool_parser_request=tool_parser_request
            )
        finally:
            self._release_counter(counter)

    def _chat_routing_key(self, messages: list[dict]) -> str:
        try:
            return str(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            return repr(messages)

    def chat(self, messages: list[dict], *args, **kwargs):
        """Route a chat call to one member using templated-prompt affinity."""
        _idx, member, counter = self._select_and_acquire(self._chat_routing_key(messages))
        try:
            result = member.chat(messages, *args, **kwargs)
        except BaseException:
            self._release_counter(counter)
            raise
        if hasattr(result, "__next__"):
            return _ReleasedIterator(result, lambda: self._release_counter(counter))
        self._release_counter(counter)
        return result

    @staticmethod
    def _stream_usage_kwargs(stream_fn, usage_callback) -> dict[str, typing.Any]:
        if usage_callback is None:
            return {}
        try:
            param = inspect.signature(stream_fn).parameters.get("usage_callback")
        except (TypeError, ValueError):
            return {}
        if param is not None and param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            return {"usage_callback": usage_callback}
        return {}

    def _route_chat_stream(
        self,
        method_name: str,
        *,
        messages: list[dict],
        usage_callback: typing.Callable[[int, int], None] | None = None,
        **kwargs,
    ):
        _idx, member, counter = self._select_and_acquire(self._chat_routing_key(messages))
        try:
            stream_fn = getattr(member, method_name)
            yield from stream_fn(messages=messages, **kwargs, **self._stream_usage_kwargs(stream_fn, usage_callback))
        finally:
            self._release_counter(counter)

    def iter_chat_completion_stream(
        self, *, messages: list[dict], usage_callback: typing.Callable[[int, int], None] | None = None, **kwargs
    ):
        """Route chat completion chunks and optional cumulative usage progress."""
        yield from self._route_chat_stream(
            "iter_chat_completion_stream", messages=messages, usage_callback=usage_callback, **kwargs
        )

    def iter_responses_stream(
        self, *, messages: list[dict], usage_callback: typing.Callable[[int, int], None] | None = None, **kwargs
    ):
        """Route Responses API frames and optional cumulative usage progress."""
        yield from self._route_chat_stream(
            "iter_responses_stream", messages=messages, usage_callback=usage_callback, **kwargs
        )

    def abort_request(self, request_id: str) -> None:
        """Cancel a request across all members (no-op on non-owners)."""
        with self._route_lock:
            members = list(self.members)
        for member in members:
            try:
                member.abort_request(request_id)
            except Exception:
                logger.debug("Routed abort failed on one member", exc_info=True)

    def close(self) -> None:
        """Release shared mmap state and close remote members."""
        with self._route_lock:
            finalizer, buf, owner_pid = self._shared_finalizer, self._shared_buf, self._shared_owner_pid
            self._shared_finalizer = self._shared_buf = self._shared_owner_pid = None
            if finalizer is not None:
                finalizer.detach()
            members = list(self.members)
            if buf is not None:
                _close_shared_buf(buf, self._front_index, owner_pid)
        for member in members:
            if (close := getattr(member, "close", None)) is not None:
                try:
                    close()
                except Exception:
                    logger.debug("Routed member close failed", exc_info=True)
