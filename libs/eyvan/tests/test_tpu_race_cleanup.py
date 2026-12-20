# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline regressions for TPU race ownership and delayed create visibility."""

import pytest
from test_tpu_race import PROJECT, FakeQueue

from eyvan.capacity.providers.gcp import tpu_race
from eyvan.capacity.providers.gcp.tpu_race import RaceOutcome, RaceTiming, TpuRace, request_name, sweep_race

ZONE = "us-east5-b"
RUN = "1234abcd"
NAME = request_name(RUN, ZONE)
FAST = RaceTiming(timeout_s=1, cleanup_timeout_s=0.01, poll_s=0.001, operation_poll_s=0.001, stagger_s=0)


def test_independent_sweep_cannot_delete_a_state_only_request() -> None:
    queue = FakeQueue({ZONE: {}})
    queue.requests[ZONE, NAME] = {"states": ["ACTIVE"], "refuse_deletes": 0}

    sweep = sweep_race(queue, project=PROJECT, zones=[ZONE], run_id=RUN, timing=FAST)

    assert not queue.deleted
    assert not sweep.clean and sweep.leftovers[ZONE] == [f"queuedResource/{NAME}"]


@pytest.mark.parametrize("node", [None, {"state": "READY"}, {"labels": {"eyvan-race": "other"}}])
def test_independent_sweep_needs_node_ownership_even_when_get_node_is_missing(node, monkeypatch) -> None:
    class NodeQueue(FakeQueue):
        def list_nodes(self, project, zone):
            return 200, [] if self.deleted else [NAME]

        def delete_node(self, project, zone, name):
            self.deleted.append((zone, name))
            return 200, {}

    queue = NodeQueue({ZONE: {}})
    if node is not None:
        monkeypatch.setattr(queue, "get_node", lambda *args: (404, {}) if queue.deleted else (200, node), raising=False)

    sweep = sweep_race(queue, project=PROJECT, zones=[ZONE], run_id=RUN, timing=FAST)

    assert not queue.deleted
    assert not sweep.clean and sweep.leftovers[ZONE] == [f"node/{NAME}"]


@pytest.mark.parametrize("appears", [True, False])
def test_accepted_create_is_not_gone_after_a_get_timeout_404_and_two_empty_lists(appears, monkeypatch) -> None:
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    class Delayed(FakeQueue):
        gets = 0
        listings = 0

        def get(self, project, zone, name):
            self.gets += 1
            if self.gets == 1:
                raise TimeoutError("first GET timed out")
            if not appears or now < 0.003:
                return 404, {}
            return super().get(project, zone, name)

        def list_requests(self, project, zone):
            self.listings += 1
            if self.listings <= 2 or not appears or now < 0.003:
                return 200, []
            return super().list_requests(project, zone)

    monkeypatch.setattr(tpu_race.time, "sleep", sleep)
    queue = Delayed({ZONE: {"states": ["ACTIVE"]}})
    report = TpuRace(queue, project=PROJECT, accelerator_type="v6e-8", run_id=RUN, timing=FAST, clock=lambda: now).run()

    [result] = report.zones
    assert result.outcome is RaceOutcome.ERROR and result.accepted_after_s is not None
    if appears:
        assert queue.deleted == [(ZONE, NAME)] and not queue.requests
        assert report.clean and result.cleanup == "deleted"
    else:
        assert not report.clean and result.cleanup == "create not settled"
        assert report.sweep is not None and ZONE in report.sweep.unreadable
        assert not queue.deleted and now == pytest.approx(FAST.cleanup_timeout_s)
