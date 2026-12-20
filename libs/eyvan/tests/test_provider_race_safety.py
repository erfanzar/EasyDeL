# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline race regressions: one workload budget and exact loser ownership."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_aws_capacity import FakeEc2, context, desired
from test_capacity_race_policy_and_quota_refresh import _pool as capacity_pool
from test_capacity_race_policy_and_quota_refresh import _spec
from test_gcp_driver import FakeProvider, make_driver
from test_gcp_driver import desired as gcp_desired
from test_racing_zones import ZONES, _pool, _workload
from test_tpu_race import PROJECT, FakeQueue

from eyvan.capacity.drivers.aws import AwsEc2CapacityDriver
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CapacityStatus,
    StaleMutationError,
)
from eyvan.capacity.fleet_state import FleetStateStore
from eyvan.capacity.planning import CapacitySimulation
from eyvan.capacity.providers.aws.instances import FENCE_TAG, GENERATION_TAG
from eyvan.capacity.providers.gcp import GcpQueuedResourceState, QueuedResource
from eyvan.capacity.providers.gcp.tpu_race import RaceOutcome, RaceTiming, TpuRace, request_name, sweep_race
from eyvan.records import CellState, utcnow

ZONE = ZONES[0]
RUN = "1234abcd"
NAME = request_name(RUN, ZONE)
FAST = RaceTiming(timeout_s=0.01, cleanup_timeout_s=0.1, poll_s=0.001, operation_poll_s=0.001, stagger_s=0)


def test_virtual_and_acquiring_seeds_share_one_width_budget() -> None:
    primary, second, third = (f"pool-{z}" for z in ZONES)
    workload = _workload(alternates=(second, third), cell_group_count=2)
    counts = {primary: [], second: [1], third: []}
    ids = {primary: [], second: [workload.id], third: []}
    CapacitySimulation._race_alternates(
        counts, ids, by_workload_id={workload.id: workload}, race_width=2, seeds=((third, workload.id, 1),)
    )
    assert ids[primary] == [], "the other two pools already occupy both race slots"


@pytest.mark.parametrize("width", [1, 2])
def test_virtual_primaries_consume_slots_as_they_are_selected(width: int) -> None:
    pools = tuple(_pool(zone) for zone in ZONES)
    workload = _workload(alternates=(pools[1].id, pools[2].id), cell_group_count=2)
    owned = frozenset({pools[2].id}) if width == 2 else frozenset()
    simulation = CapacitySimulation(
        (), {"a": pools[0].id, "b": pools[1].id}, {"a": 1, "b": 1}, owned_pool_ids={workload.id: owned}
    )
    leases = tuple(SimpleNamespace(cell_id=cell_id, workload_id=workload.id) for cell_id in ("a", "b"))
    result = SimpleNamespace(placements=(SimpleNamespace(all_leases=leases),))
    demand = simulation.demand(pools, (), result, (workload,), race_width=width)
    assert {pid for pid, row in demand.items() if row.virtual_workload_ids} == {pools[0].id}
    assert simulation.owned_pool_ids[workload.id] == owned


@pytest.mark.parametrize("acquiring_first", [False, True])
def test_acquiring_placement_counts_before_any_new_virtual_primary(acquiring_first: bool) -> None:
    pools = tuple(_pool(zone) for zone in ZONES)
    workload = _workload(alternates=(pools[1].id,), cell_group_count=2)
    # A shared cell has no autoscale_request_workload_id, but is already being acquired.
    simulation = CapacitySimulation(
        (), {"new": pools[0].id, "shared": pools[1].id}, {"new": 1}, acquiring_cell_ids={"shared": 1}
    )
    order = ("shared", "new") if acquiring_first else ("new", "shared")
    leases = tuple(SimpleNamespace(cell_id=cell_id, workload_id=workload.id) for cell_id in order)
    result = SimpleNamespace(placements=(SimpleNamespace(all_leases=leases),))
    demand = simulation.demand(pools, (), result, (workload,))
    assert not demand[pools[0].id].virtual_workload_ids


@pytest.mark.parametrize("width", [0, -1, 1.5, True])
def test_invalid_width_never_rounds_up_or_silently_disables_racing(width) -> None:
    simulation = CapacitySimulation((), {}, {})
    with pytest.raises(ValueError, match="race_width"):
        simulation.demand((), (), SimpleNamespace(placements=()), race_width=width)


def test_default_width_does_not_add_a_new_primary_before_a_late_loser_is_released() -> None:
    pools = tuple(_pool(zone) for zone in ZONES)
    workload = _workload(alternates=(pools[1].id,))
    simulation = CapacitySimulation(
        (), {"new": pools[0].id}, {"new": 1}, owned_pool_ids={workload.id: frozenset({pools[1].id})}
    )
    lease = SimpleNamespace(cell_id="new", workload_id=workload.id)
    result = SimpleNamespace(placements=(SimpleNamespace(all_leases=(lease,)),))
    demand = simulation.demand(pools, (), result, (workload,))
    assert not demand[pools[0].id].virtual_workload_ids


@pytest.mark.parametrize("state", [CellState.UNAVAILABLE, CellState.DELETING])
def test_an_inconclusive_request_holds_a_slot_until_released(state) -> None:
    pools = tuple(_pool(zone) for zone in ZONES)
    workload = _workload(alternates=(pools[1].id, pools[2].id))
    late = (
        pools[1]
        .make_cell("late", autoscale_request_workload_id=workload.id)
        .model_copy(update={"state": state, "provider_failure_code": CapacityProviderFailureCode.PROVIDER_UNAVAILABLE})
    )
    simulation = CapacitySimulation.build(pools, (late,), (workload,), (), utcnow())
    assert simulation.owned_pool_ids[workload.id] == {late.pool_id}


def test_same_pool_does_not_get_a_second_launch_while_the_first_is_deleting() -> None:
    pools = (capacity_pool("main"), capacity_pool("alternate"))
    workload = _workload(alternates=()).model_copy(update={"spec": _spec(pools[0], pools[1:])})
    late = (
        pools[0]
        .make_cell("late", autoscale_request_workload_id=workload.id)
        .model_copy(update={"state": CellState.DELETING})
    )
    simulation = CapacitySimulation.build(pools, (late,), (workload,), (), utcnow())
    cell_id = next(iter(simulation.virtual_worker_count_by_cell_id))
    lease = SimpleNamespace(cell_id=cell_id, workload_id=workload.id)
    result = SimpleNamespace(placements=(SimpleNamespace(all_leases=(lease,)),))
    demand = simulation.demand(pools, (), result, (workload,))
    assert not demand[pools[0].id].virtual_workload_ids


def test_ec2_release_uses_launch_ownership_even_after_a_new_drain_fence(tmp_path) -> None:
    api = FakeEc2()
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(tmp_path / "state.json")), api=api)
    driver.apply_capacity("cell", desired(), context("launch"))
    owned = next(iter(api.instances.values()))
    for tag, value in ((FENCE_TAG, "other"), (GENERATION_TAG, "99")):
        api.instances[tag] = replace(owned, instance_id=tag, tags={**owned.tags, tag: value})
    driver.drain("cell", context("drain", generation=2, token="new"))
    driver.release("cell", context("release", generation=3, token="release"))
    assert api.terminated == [owned.instance_id]


def test_ec2_timeout_then_release_replay_finds_late_instance_and_retries_cleanup(tmp_path) -> None:
    class LostReply(FakeEc2):
        def run_instances(self, params):
            (self.late,) = super().run_instances(params)
            self.instances.clear()
            raise TimeoutError("reply lost")

    api = LostReply()
    state = FleetStateStore.from_uri(str(tmp_path / "state.json"))
    driver = AwsEc2CapacityDriver(state, api=api)
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell", desired(), context("launch"))
    release = context("release", generation=2, token="new")
    with pytest.raises(CapacityProviderError) as pending:
        driver.release("cell", release)
    assert pending.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and pending.value.retryable
    api.instances[api.late.instance_id] = api.late
    replay = AwsEc2CapacityDriver(state, api=api)
    with pytest.raises(StaleMutationError):
        replay.release("cell", replace(release, fencing_token="wrong"))
    assert not api.terminated
    with api.failing(TimeoutError("try again")), pytest.raises(TimeoutError):
        replay.release("cell", release)
    replay.release("cell", release)
    assert api.live_for("cell") == 0


def test_ec2_launch_finishing_after_release_is_immediately_rolled_back(tmp_path) -> None:
    release = context("release", generation=2, token="new")

    class Delayed(FakeEc2):
        def run_instances(self, params):
            with pytest.raises(CapacityProviderError) as pending:
                driver.release("cell", release)
            assert pending.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and pending.value.retryable
            return super().run_instances(params)

    api = Delayed()
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(tmp_path / "state.json")), api=api)
    with pytest.raises(StaleMutationError):
        driver.apply_capacity("cell", desired(), context("launch"))
    assert api.live_for("cell") == 0
    assert driver.release("cell", release).state is CapacityStatus.RELEASED


def test_gcp_timeout_then_release_replay_rechecks_only_owned_resource(tmp_path) -> None:
    class LostReply(FakeProvider):
        visible = False

        def ensure(self, record):
            self.late = (record.qr_id, record.project, record.zone, record.metadata["management_uid"])
            raise TimeoutError("reply lost")

        def describe_qr(self, qr_id, *, project, zone):
            assert (qr_id, project, zone) == self.late[:3]
            if not self.visible:
                return None
            labels = {"eyvan-uid": self.late[3]}
            return QueuedResource(qr_id, GcpQueuedResourceState.ACTIVE, (), None, {"labels": labels})

    provider = LostReply()
    _, _, driver = make_driver(tmp_path, provider)
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell", gcp_desired(), context("launch"))
    release = context("release", generation=2, token="new")
    with pytest.raises(CapacityProviderError) as pending:
        driver.release("cell", release)
    assert pending.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and pending.value.retryable
    assert not provider.deleted
    provider.visible = True
    with pytest.raises(StaleMutationError):
        driver.release("cell", replace(release, fencing_token="wrong"))
    assert not provider.deleted
    driver.release("cell", release)
    assert provider.deleted == [provider.late[:3]]
    assert provider.deleted_ownership_uids == [provider.late[3]]


def _race(api, **kwargs):
    return TpuRace(api, project=PROJECT, accelerator_type="v6e-8", run_id=RUN, timing=FAST, **kwargs).run()


@pytest.mark.parametrize("keep", [False, True])
def test_tpu_name_conflict_is_neither_a_grant_nor_a_cleanup_target(keep) -> None:
    class Conflict(FakeQueue):
        def create(self, project, zone, name, body):
            return 409, {"error": {"message": "already exists"}}

    api = Conflict({ZONE: {}})
    api.requests[ZONE, NAME] = {"states": ["ACTIVE"], "refuse_deletes": 0}
    report = _race(api, keep_first=keep)
    assert not api.deleted and report.kept is None
    assert report.zones[0].outcome is RaceOutcome.REJECTED


def test_sweep_ignores_prefix_collisions_and_foreign_labels() -> None:
    class Foreign(FakeQueue):
        def get(self, project, zone, name):
            return 200, {"tpu": {"nodeSpec": [{"node": {"labels": {"eyvan-race": "other"}}}]}}

    api = Foreign({ZONE: {}})
    for name in (NAME, NAME + "-sibling"):
        api.requests[ZONE, name] = {"states": ["ACTIVE"], "refuse_deletes": 0}
    sweep_race(api, project=PROJECT, zones=[ZONE], run_id=RUN, timing=FAST)
    assert not api.deleted


def test_unconfirmed_create_cannot_authorize_sweep_of_an_unlabelled_resource() -> None:
    class LostReply(FakeQueue):
        def create(self, project, zone, name, body):
            raise TimeoutError("reply lost")

    api = LostReply({ZONE: {}})
    api.requests[ZONE, NAME] = {"states": ["ACTIVE"], "refuse_deletes": 0}
    report = _race(api)
    assert not api.deleted and not report.clean


def test_grant_returned_after_timeout_cannot_become_the_winner() -> None:
    now = [0.0]
    api = FakeQueue({ZONE: {"states": ["ACTIVE"]}})
    api.on_get.append(lambda zone: now.__setitem__(0, 5.0))
    report = _race(api, keep_first=True, clock=lambda: now[0])
    assert report.kept is None and not api.requests and report.clean


def test_retry_after_cleanup_transport_error_confirms_removal() -> None:
    class Flaky(FakeQueue):
        attempts = 0

        def delete(self, project, zone, name):
            self.attempts += 1
            if self.attempts == 1:
                raise TimeoutError("could not issue delete")
            return super().delete(project, zone, name)

    api = Flaky({ZONE: {"states": ["ACTIVE"]}})
    report = _race(api)
    assert api.attempts == 2 and not api.requests and report.clean


def test_operation_poll_error_still_cleans_the_accepted_request() -> None:
    class PollError(FakeQueue):
        def operation(self, name):
            return 403, {"error": {"message": "cannot read operation"}}

    api = PollError({ZONE: {}})
    report = _race(api)
    assert report.zones[0].outcome is RaceOutcome.ERROR
    assert not api.requests and report.clean


def test_tpu_cleanup_waits_for_inflight_operation_after_acquisition_timeout() -> None:
    class Late(FakeQueue):
        done = False

        def create(self, project, zone, name, body):
            return 200, {"name": "operations/late", "done": False}

        def operation(self, name):
            self.done = True
            self.requests[ZONE, NAME] = {"states": ["ACTIVE"], "refuse_deletes": 1}
            return 200, {"done": True}

    api = Late({ZONE: {}})
    report = TpuRace(api, project=PROJECT, accelerator_type="v6e-8", run_id=RUN, timing=replace(FAST, timeout_s=0)).run()
    assert report.zones[0].outcome is RaceOutcome.WAITING
    assert api.done and api.deleted == [(ZONE, NAME)] and not api.requests
    assert report.clean


def test_unsettled_operation_is_not_reported_clean_after_an_empty_listing() -> None:
    class Unsettled(FakeQueue):
        def create(self, project, zone, name, body):
            return 200, {"name": "operations/late", "done": False}

        def operation(self, name):
            return 200, {"done": False}

    report = _race(Unsettled({ZONE: {}}))
    assert not report.clean and report.zones[0].cleanup != "deleted"


def test_lost_tpu_create_reply_is_reconciled_even_when_first_listing_is_empty() -> None:
    class Late(FakeQueue):
        reads = 0

        def create(self, project, zone, name, body):
            self.body = body
            raise TimeoutError("lost reply")

        def list_requests(self, project, zone):
            self.reads += 1
            if self.reads == 2:
                self.requests[ZONE, NAME] = {"states": ["ACTIVE"], "refuse_deletes": 1}
            return super().list_requests(project, zone)

        def get(self, project, zone, name):
            status, doc = super().get(project, zone, name)
            return status, {**doc, **self.body} if status == 200 else doc

    api = Late({ZONE: {}})
    report = _race(api)
    assert report.zones[0].outcome is RaceOutcome.ERROR
    assert api.deleted == [(ZONE, NAME)] and not api.requests and report.clean
