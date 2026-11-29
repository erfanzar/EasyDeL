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

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from easydel.inference.esurge.engine.registry import RequestRecord, RequestRegistry
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput, eSurge
from easydel.inference.sampling_params import SamplingParams


def _make_stub_engine() -> eSurge:
    engine = object.__new__(eSurge)
    registry = RequestRegistry(max_outputs=None)
    engine._registry = registry
    engine._active_requests = registry.records
    engine._request_outputs = registry.outputs
    engine._request_events = registry.events
    engine._max_request_outputs = registry.max_outputs
    engine._finished_request_ids = registry.finished_ids
    engine._request_lock = registry.request_lock
    engine._output_lock = registry.output_lock
    engine._output_event = registry.output_event
    engine._scheduler_running = True
    engine._scheduler_exception = None
    engine._distributed_mode = True
    engine._orphan_calls = 0

    def _raise_if_failed():
        if engine._scheduler_exception is not None:
            raise engine._scheduler_exception

    def _ensure_running(*, context: str = ""):
        return None

    def _prepare_sp(sp, *, request_id: str, prompt: str):
        return sp

    def _add_request(req_id, prompt, sp, **kwargs):
        ro = RequestOutput(
            request_id=req_id,
            prompt=prompt,
            prompt_token_ids=list(kwargs.get("prompt_token_ids") or [1, 2]),
            outputs=[CompletionOutput(index=0, text="", token_ids=[])],
            finished=False,
        )
        rec = RequestRecord(
            prompt=prompt,
            prompt_token_ids=list(kwargs.get("prompt_token_ids") or [1, 2]),
            sampling_params=sp,
        )
        registry.retain_output(req_id)
        registry.register(req_id, rec, ro)
        return []

    def _recover_orphan(req_id: str) -> bool:
        engine._orphan_calls += 1
        return False

    def _release_consumer(req_id: str) -> None:
        registry.release_output(req_id)
        registry.pop_finish_event(req_id)

    def _abort(req_id: str) -> None:
        with registry.output_lock:
            ro = registry.outputs.get(req_id)
            if ro is not None:
                ro.finished = True
                ro.outputs[0].finish_reason = "abort"
        registry.mark_finished(req_id)

    engine._raise_if_scheduler_failed = _raise_if_failed
    engine._ensure_scheduler_running = _ensure_running
    engine._prepare_sampling_params_for_request = _prepare_sp
    engine._add_request = _add_request
    engine._recover_orphaned_request = _recover_orphan
    engine._release_output_consumer = _release_consumer
    engine._track_finished_output = lambda rid: None
    engine.abort_request = _abort
    engine._submit_scheduler_requests = lambda reqs: None
    return engine


@pytest.mark.cpu_ok
def test_single_request_generate_avoids_thundering_herd_on_intermediate_tokens():
    """Concurrent generate() waiters must stay asleep across intermediate token notifications."""
    engine = _make_stub_engine()
    registry = engine._registry
    num_waiters = 32
    req_ids = [f"req-{i}" for i in range(num_waiters)]
    wait_calls = [0] * num_waiters
    entered = threading.Barrier(num_waiters + 1)

    orig_get_finish_event = registry.get_finish_event

    def _counting_get_finish_event(rid: str):
        ev = orig_get_finish_event(rid)
        if ev is None:
            return None
        idx = int(rid.split("-")[1])

        class _CountingEvent:
            def wait(self, timeout=None):
                wait_calls[idx] += 1
                if wait_calls[idx] == 1:
                    entered.wait(timeout=5.0)
                return ev.wait(timeout=timeout)

            def is_set(self):
                return ev.is_set()

            def clear(self):
                ev.clear()

        return _CountingEvent()

    registry.get_finish_event = _counting_get_finish_event

    sp = SamplingParams(max_tokens=16, temperature=0.0)

    def _call(rid: str):
        return engine.generate(
            prompts=[""], prompt_token_ids=[[1, 2, 3]], request_id=[rid], sampling_params=sp, use_tqdm=False
        )

    with ThreadPoolExecutor(max_workers=num_waiters) as pool:
        futs = [pool.submit(_call, rid) for rid in req_ids]
        entered.wait(timeout=5.0)

        # Simulate 100 intermediate decode steps notifying streaming/global waiters.
        for _ in range(100):
            registry.notify_output_change()

        # None of the 32 blocking generate() threads should have woken up or polled orphan recovery.
        assert all(c == 1 for c in wait_calls), f"Unexpected thundering-herd wakeups: {wait_calls}"
        assert engine._orphan_calls == 0

        # Finish requests one by one and confirm each waiter wakes once and returns cleanly.
        for rid in req_ids:
            with registry.output_lock:
                ro = registry.outputs[rid]
                ro.outputs[0].text = f"done-{rid}"
                ro.outputs[0].finish_reason = "stop"
                ro.finished = True
            registry.mark_finished(rid)

        results = [f.result(timeout=5.0) for f in futs]

    assert [r[0].outputs[0].text for r in results] == [f"done-{rid}" for rid in req_ids]
    assert all(c == 1 for c in wait_calls)
    assert engine._orphan_calls == 0
    assert registry.finish_events == {}


@pytest.mark.cpu_ok
def test_batch_generate_uses_finish_version_and_preserves_order():
    """Multi-prompt generate() waits on completion version rather than every intermediate token."""
    engine = _make_stub_engine()
    registry = engine._registry
    req_ids = ["b-0", "b-1", "b-2"]
    finish_wait_calls = 0
    orig_wait = registry.wait_for_finish_change
    first_wait_entered = threading.Event()

    def _counting_wait(last_version: int, timeout: float):
        nonlocal finish_wait_calls
        finish_wait_calls += 1
        first_wait_entered.set()
        return orig_wait(last_version, timeout)

    registry.wait_for_finish_change = _counting_wait
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    out_holder: list[list[RequestOutput]] = []

    def _run():
        out_holder.append(
            engine.generate(
                prompts=["", "", ""],
                prompt_token_ids=[[1], [2], [3]],
                request_id=req_ids,
                sampling_params=sp,
                use_tqdm=False,
            )
        )

    t = threading.Thread(target=_run)
    t.start()
    assert first_wait_entered.wait(timeout=5.0)

    for _ in range(50):
        registry.notify_output_change()
    assert finish_wait_calls == 1

    # Complete out of order: b-2, then b-0 + b-1 together.
    with registry.output_lock:
        registry.outputs["b-2"].outputs[0].finish_reason = "stop"
        registry.outputs["b-2"].finished = True
    registry.mark_finished("b-2")
    time.sleep(0.02)
    with registry.output_lock:
        for rid in ("b-0", "b-1"):
            registry.outputs[rid].outputs[0].finish_reason = "stop"
            registry.outputs[rid].finished = True
    registry.mark_finished_many(("b-0", "b-1"))

    t.join(timeout=5.0)
    assert not t.is_alive()
    assert [o.request_id for o in out_holder[0]] == req_ids
    assert finish_wait_calls <= 3
    assert registry.finish_events == {}


@pytest.mark.cpu_ok
def test_signal_all_wakes_generate_waiter_immediately_on_scheduler_failure():
    """Scheduler crashes must wake finish_event waiters immediately via signal_all()."""
    engine = _make_stub_engine()
    registry = engine._registry
    sp = SamplingParams(max_tokens=8, temperature=0.0)
    err_holder: list[BaseException] = []

    def _run():
        try:
            engine.generate(
                prompts=[""], prompt_token_ids=[[1, 2]], request_id=["crash-0"], sampling_params=sp, use_tqdm=False
            )
        except BaseException as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    deadline = time.monotonic() + 5.0
    while "crash-0" not in registry.finish_events and time.monotonic() < deadline:
        time.sleep(0.005)
    assert "crash-0" in registry.finish_events

    t0 = time.monotonic()
    engine._scheduler_exception = RuntimeError("boom")
    registry.signal_all()
    t.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert not t.is_alive()
    assert elapsed < 0.5
    assert len(err_holder) == 1 and "boom" in str(err_holder[0])
    assert "crash-0" not in registry.finish_events
