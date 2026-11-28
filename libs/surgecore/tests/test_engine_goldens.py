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

"""Parity of surgecore's EngineCore with eSurge's former Python scheduler, through the Python binding.

``data/engine_goldens.npz`` holds one call log per case, captured from the Python scheduler (single-rank, async and
data-parallel) with a fake runner; its header names the source module and the commit. Each log is a zigzag-LEB128
varint stream: a config block, then ``ADD`` (a request and the rank it was routed to), ``FINISH`` (an abort or a
stop-string finish), ``SCHEDULE`` (the expected plan: per entry the request, scheduled and computed tokens, whether
it samples, its kind and its page ids per group; then the preempted and finished sets and the snapshot pairs) and
``COMMIT`` (the sampled tokens of the oldest uncommitted plan and the expected events). Every case must be
reproduced exactly, and the core's invariant check must pass after every call.
"""

from __future__ import annotations

import numpy as np
import pytest
from _engine_golden_harness import load_fixture, one_token_each, replay_log
from surgecore._native import CoreClosed, EngineCore

pytestmark = pytest.mark.cpu_ok

_HEADER, _NAMES, _OFFSETS, _LOG = load_fixture("engine_goldens.npz")


def test_fixture_header_names_only_source_and_commit():
    assert _HEADER == {"commit": "c499246765d4", "source": "easydel.inference.esurge.scheduler"}
    assert len(_NAMES) == 108


@pytest.mark.parametrize("index", range(len(_NAMES)), ids=_NAMES)
def test_golden_case_reproduces(index: int):
    assert replay_log(_LOG[_OFFSETS[index] : _OFFSETS[index + 1]], extended=False) > 0


def _small_core(**kw) -> EngineCore:
    args = dict(max_rows=4, max_model_len=64, num_pages=32, dp_size=1, groups=np.asarray([[0, 4, 0]], np.int32))
    args.update(token_budget=16, async_scheduling=False)
    args.update(kw)
    return EngineCore(**args)


def _add(core: EngineCore, prompts: list[list[int]], max_tokens: int = 4):
    flat = [t for p in prompts for t in p]
    offs = np.cumsum([0] + [len(p) for p in prompts]).astype(np.int32)
    return core.add_requests(
        prompt_tokens=np.asarray(flat, np.int32),
        prompt_offsets=offs,
        max_tokens=np.full(len(prompts), max_tokens, np.int64),
    )


def test_admission_is_atomic():
    core = _small_core()
    with pytest.raises(ValueError):
        _add(core, [[7, 8, 9], list(range(64))])
    assert core.counts().tolist()[:2] == [0, 0]
    assert _add(core, [[7, 8, 9]]).size == 1


def test_plans_commit_in_dispatch_order_and_shutdown_closes():
    core = _small_core(async_scheduling=True)
    _add(core, [[7, 8, 9], [10, 11]])
    first = core.schedule()
    second = core.schedule()
    assert first.n == 2 and second.n == 2
    with pytest.raises(ValueError):
        core.commit(second, **one_token_each([1, 1]))
    ev = core.commit(first, **one_token_each([20, 21]))
    assert ev.tokens.tolist() == [20, 21]
    core.commit(second, **one_token_each([22, 23]))
    core.check()
    core.shutdown()
    with pytest.raises(CoreClosed):
        core.schedule()


def test_finish_frees_pages_and_reports_once():
    core = _small_core()
    (h,) = _add(core, [[7, 8, 9, 10, 11]]).tolist()
    plan = core.schedule()
    free_before = core.counts().tolist()[2]
    assert core.finish(np.asarray([h, h], np.int64), 3).tolist() == [h]
    assert core.counts().tolist()[2] > free_before
    core.commit(plan, **one_token_each([30]))
    assert core.schedule().finished.tolist() == [h]
    assert core.schedule().finished.size == 0
    core.check()
