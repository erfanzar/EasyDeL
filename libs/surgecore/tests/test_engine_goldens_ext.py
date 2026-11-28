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

"""Parity of surgecore's EngineCore with eSurge's former Python scheduler on the extended cases, through the binding.

``data/engine_goldens_ext.npz`` holds call logs captured from the Python scheduler with a fake runner that covers
speculative decoding (synchronous drafts, seeded acceptance, EAGLE lookahead, budget trims, stops and length limits
inside accepted drafts, drafts returned as ``None``), entries absent from the runner output or listed without a
sampled row, multimodal page keys (``hash_extra`` with image spans), request-count buckets, ``include_finished_set``,
the structured-output pending flag, and the scheduler determinism scenario (sync and async). The encoding is the one
of ``test_engine_goldens.py`` with the ops ``ADD2``, ``SCHEDULE2`` and ``COMMIT2``, which add per entry the
scheduled drafts and the fed tokens, per plan the structured-pending flag, the request bucket and the common prefix
pages, and per commit the runner output's presence codes, accepted counts and new drafts, each event's logprob start
and the finished set. Every case must be reproduced exactly, and the invariant check must pass after every call.
"""

from __future__ import annotations

import pytest
from _engine_golden_harness import load_fixture, replay_log

pytestmark = pytest.mark.cpu_ok

_HEADER, _NAMES, _OFFSETS, _LOG = load_fixture("engine_goldens_ext.npz")


def test_extended_fixture_header_names_only_source_and_commit():
    assert _HEADER == {"commit": "c499246765d4", "source": "easydel.inference.esurge.scheduler"}
    assert len(_NAMES) == 53


@pytest.mark.parametrize("index", range(len(_NAMES)), ids=_NAMES)
def test_extended_golden_case_reproduces(index: int):
    assert replay_log(_LOG[_OFFSETS[index] : _OFFSETS[index + 1]], extended=True) > 0
