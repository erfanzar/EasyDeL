# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The EC2 driver, and the fake EC2 it is held against.

The second cloud, written against the boundary the first one was cleaned up to
expose. What is asserted here is not "AWS works" -- nothing in this file has run
against an AWS account, and saying otherwise would be the most expensive kind of
wrong. It is that the driver's *ownership* discipline holds: an instance is
adopted only when its tags prove which cell and which incarnation asked for it,
a launch that may or may not have happened is retried without doubling, and
release frees the substrate before it forgets the pointer to it.

The fake models the parts of EC2 that decide those questions: tags, the client
token's idempotency, instance states, and the two ways a call can fail.
"""

from __future__ import annotations

import base64
import typing as tp
from contextlib import contextmanager
from dataclasses import replace

import pytest

from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.aws import AwsEc2CapacityDriver
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.fleet_state import FleetStateStore
from eyvan.capacity.providers.aws.api import Ec2Instance, HttpEc2Api, failure_for, parse_error, parse_instances
from eyvan.capacity.providers.aws.instances import CELL_TAG, FENCE_TAG, GENERATION_TAG, client_token
from eyvan.capacity.providers.aws.signing import AwsCredentials


class FakeEc2:
    """The parts of EC2 that decide whether the driver is correct.

    Client-token idempotency is modelled because it is the mechanism the driver
    relies on to retry an inconclusive launch: a fake that launched a second
    instance for a repeated token would make the driver look wrong, and one that
    ignored the token entirely would make it look right for free.
    """

    def __init__(self) -> None:
        self.instances: dict[str, Ec2Instance] = {}
        self.launches: list[dict[str, str]] = []
        self.terminated: list[str] = []
        self._tokens: dict[tuple[str, str], str] = {}
        self._next = 1
        self._fail: Exception | None = None
        self.spot_statuses: dict[str, str] = {}

    # -- failure injection ----------------------------------------------------

    @contextmanager
    def failing(self, error: Exception) -> tp.Iterator[None]:
        self._fail = error
        try:
            yield
        finally:
            self._fail = None

    def _check(self) -> None:
        if self._fail is not None:
            raise self._fail

    # -- the four actions -----------------------------------------------------

    def run_instances(self, params: tp.Mapping[str, str]) -> list[Ec2Instance]:
        self._check()
        self.launches.append(dict(params))
        token = params.get("ClientToken", "")
        # An explicit AZ or an implicit one (a subnet) makes idempotency zonal.
        scope = (token, params.get("Placement.AvailabilityZone") or params.get("SubnetId", ""))
        if token and scope in self._tokens:
            return [self.instances[self._tokens[scope]]]
        instance_id = f"i-{self._next:012x}"
        self._next += 1
        tags = {
            params[f"TagSpecification.1.Tag.{index}.Key"]: params[f"TagSpecification.1.Tag.{index}.Value"]
            for index in range(1, 9)
            if f"TagSpecification.1.Tag.{index}.Key" in params
        }
        instance = Ec2Instance(
            instance_id=instance_id,
            state="running",
            tags=tags,
            private_ip=f"10.0.0.{self._next}",
            instance_type=params.get("InstanceType"),
            availability_zone=params.get("Placement.AvailabilityZone"),
        )
        self.instances[instance_id] = instance
        if token:
            self._tokens[scope] = instance_id
        return [instance]

    def describe_instances(self, filters: tp.Mapping[str, str]) -> list[Ec2Instance]:
        self._check()
        matched = list(self.instances.values())
        for name, value in filters.items():
            if name.startswith("tag:"):
                key = name.removeprefix("tag:")
                matched = [item for item in matched if item.tags.get(key) == value]
        return matched

    def terminate_instances(self, instance_ids: tp.Sequence[str]) -> None:
        self._check()
        for instance_id in instance_ids:
            self.terminated.append(instance_id)
            current = self.instances.get(instance_id)
            if current is not None:
                self.instances[instance_id] = Ec2Instance(
                    instance_id=current.instance_id,
                    state="terminated",
                    tags=current.tags,
                )

    def create_tags(self, instance_ids: tp.Sequence[str], tags: tp.Mapping[str, str]) -> None:
        self._check()
        for instance_id in instance_ids:
            current = self.instances[instance_id]
            self.instances[instance_id] = Ec2Instance(
                instance_id=current.instance_id,
                state=current.state,
                tags={**current.tags, **tags},
                private_ip=current.private_ip,
            )

    def describe_spot_instance_requests(self, instance_ids: tp.Sequence[str]) -> dict[str, str]:
        """Return the reclamation notices this fake has been told about."""

        self._check()
        return {
            instance_id: self.spot_statuses[instance_id]
            for instance_id in instance_ids
            if instance_id in self.spot_statuses
        }

    # -- what conformance counts ---------------------------------------------

    def live_for(self, cell_id: str) -> int:
        return sum(
            1 for item in self.instances.values() if item.tags.get(CELL_TAG) == cell_id and item.state != "terminated"
        )


def desired(**overrides: object) -> dict[str, object]:
    document = {
        "capacity_backend": "aws-ec2",
        "executor": "eyvan-native",
        "capacity_class": "on_demand",
        "accelerator_type": "cpu",
        "region": "us-east-1",
        "zone": "us-east-1a",
        "image_id": "ami-0123456789abcdef0",
        "instance_type": "m6i.large",
        "subnet_id": "subnet-abc",
    }
    document.update(overrides)
    return document


def context(key: str, *, generation: int = 1, token: str = "fence-1") -> MutationContext:
    return MutationContext(idempotency_key=key, generation=generation, fencing_token=token)


@pytest.fixture
def driver(tmp_path) -> AwsEc2CapacityDriver:
    return AwsEc2CapacityDriver(
        FleetStateStore.from_uri(str(tmp_path / "state.json")),
        api=FakeEc2(),
    )


# --------------------------------------------------------------------------- launching


def test_a_launch_tags_the_instance_with_who_asked_for_it(driver) -> None:
    """EC2 offers nowhere else to record ownership, so the tags are the fence."""

    driver.apply_capacity("cell-a", desired(), context("apply-1"))

    instance = next(iter(driver.api.instances.values()))
    assert instance.tags[CELL_TAG] == "cell-a"
    assert instance.tags[GENERATION_TAG] == "1"
    assert instance.tags[FENCE_TAG] == "fence-1"


def test_tags_are_applied_in_the_launch_call_rather_than_afterwards(driver) -> None:
    """A separate CreateTags leaves a window holding an unrecognisable instance.

    That window is precisely when a crash is likeliest, because it is the same
    instant the durable record is being written.
    """

    driver.apply_capacity("cell-a", desired(), context("apply-1"))

    launch = driver.api.launches[0]
    assert launch["TagSpecification.1.ResourceType"] == "instance"
    assert any(launch[key] == "cell-a" for key in launch if key.endswith(".Value"))


def test_an_inconclusive_launch_is_retried_without_doubling(driver) -> None:
    """The failure mode this whole client-token derivation exists for.

    A retry that launched a second instance would double the bill silently, and
    one that gave up would abandon a machine nobody is watching.
    """

    driver.apply_capacity("cell-a", desired(), context("apply-1"))
    driver.apply_capacity("cell-a", desired(), context("apply-2"))

    assert driver.api.live_for("cell-a") == 1


def test_the_client_token_is_derived_from_the_fence_rather_than_generated(driver) -> None:
    """Generated afresh, EC2's idempotency window would never match anything."""

    first = client_token("cell-a", context("k1"))
    same = client_token("cell-a", context("k2"))
    other_generation = client_token("cell-a", context("k1", generation=2))

    assert first == same, "the token identifies the incarnation, not the call"
    assert first != other_generation, "a new incarnation must not adopt the previous one's instance"
    assert len(first) <= 64, "EC2 bounds the token at 64 characters"


@pytest.mark.parametrize("placement", ["zone", "subnet_id"])
@pytest.mark.parametrize("hidden", [False, True])
def test_launch_retries_cannot_change_idempotency_scope(tmp_path, placement, hidden) -> None:
    class Hidden(FakeEc2):
        def describe_instances(self, filters):
            return []

        def run_instances(self, params):
            instances = super().run_instances(params)
            if len(self.launches) == 1:
                raise TimeoutError("reply lost")
            return instances

    api = Hidden() if hidden else FakeEc2()
    path = tmp_path / "state.json"
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(path)), api=api)
    secret = "private-bootstrap-material"
    original = desired(zone=None, subnet_id=None, user_data=secret)
    original[placement] = "us-east-1a" if placement == "zone" else "subnet-abc"
    if hidden:
        with pytest.raises(TimeoutError):
            driver.apply_capacity("cell-a", original, context("apply"))
    else:
        assert driver.apply_capacity("cell-a", original, context("apply")).state is CapacityStatus.HEALTHY
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(path)), api=api)
    changed = {**original, placement: "us-east-1b" if placement == "zone" else "subnet-def"}
    for key in ("apply", "retry"):
        with pytest.raises(CapacityProviderError) as refused:
            replay.apply_capacity("cell-a", changed, context(key))
        assert refused.value.code is CapacityProviderFailureCode.CONFIGURATION
    assert len(api.launches) == api.live_for("cell-a") == 1
    assert replay.state.get("cell-a").zone == original["zone"]
    assert replay.apply_capacity("cell-a", original, context("retry")).state is CapacityStatus.HEALTHY
    assert api.launches == [api.launches[0]] * (2 if hidden else 1) and api.live_for("cell-a") == 1
    for value in (secret, api.launches[0]["UserData"]):
        assert value not in path.read_text() and value not in str(refused.value)


def test_a_spot_cell_asks_for_a_one_time_request(driver) -> None:
    """A persistent request re-launches behind Eyvan's back.

    The fleet would then be paying for a machine no cell owns and no scheduler
    can place work on -- the exact shape of the leak this driver is built to
    prevent, arriving from the provider's own convenience feature.
    """

    driver.apply_capacity("cell-a", desired(capacity_class="spot"), context("apply-1"))

    launch = driver.api.launches[0]
    assert launch["InstanceMarketOptions.MarketType"] == "spot"
    assert launch["InstanceMarketOptions.SpotOptions.SpotInstanceType"] == "one-time"


def test_user_data_reaches_ec2_base64_encoded(driver) -> None:
    """The Query API decodes UserData itself: sent raw, a cloud-init script
    boots as garbage while the instance still reads running."""

    script = "#!/bin/sh\necho booted > /var/eyvan/booted\n"
    driver.apply_capacity("cell-a", desired(user_data=script), context("apply-1"))

    wire = driver.api.launches[0]["UserData"]
    assert wire != script, "raw text on the wire is what EC2 decodes to garbage"
    assert base64.b64decode(wire, validate=True).decode("utf-8") == script


# --------------------------------------------------------------------------- ownership


def test_an_instance_from_a_previous_generation_is_not_adopted(driver) -> None:
    """Adopting one is how two incarnations end up sharing a machine."""

    driver.api.instances["i-leaked"] = Ec2Instance(
        instance_id="i-leaked",
        state="running",
        tags={CELL_TAG: "cell-a", GENERATION_TAG: "1", FENCE_TAG: "fence-1"},
        private_ip="10.9.9.9",
    )

    observation = driver.apply_capacity("cell-a", desired(), context("apply-1", generation=2, token="fence-2"))

    assert observation.metadata["instance_id"] != "i-leaked"


def test_another_owners_instance_is_not_adopted(driver) -> None:
    """Two replicas both believing they are leader produce the same generation."""

    driver.api.instances["i-other"] = Ec2Instance(
        instance_id="i-other",
        state="running",
        tags={CELL_TAG: "cell-a", GENERATION_TAG: "1", FENCE_TAG: "somebody-else"},
    )

    observation = driver.apply_capacity("cell-a", desired(), context("apply-1"))

    assert observation.metadata["instance_id"] != "i-other"


def test_an_adopted_launch_without_request_parameters_cannot_be_reissued_when_hidden(driver) -> None:
    adopted = Ec2Instance(
        instance_id="i-existing",
        state="running",
        tags={CELL_TAG: "cell-a", GENERATION_TAG: "1", FENCE_TAG: "fence-1"},
    )
    driver.api.instances[adopted.instance_id] = adopted
    assert driver.apply_capacity("cell-a", desired(), context("apply")).state is CapacityStatus.HEALTHY
    driver.api.instances.clear()
    with pytest.raises(CapacityProviderError):
        driver.apply_capacity("cell-a", desired(zone="us-east-1b"), context("retry"))
    assert not driver.api.launches
    driver.api.instances[adopted.instance_id] = adopted
    driver.drain("cell-a", context("drain", generation=2, token="fence-2"))
    assert driver.release("cell-a", context("release", generation=3, token="fence-3")).state is CapacityStatus.RELEASED
    assert driver.api.terminated == [adopted.instance_id]


def test_visible_adoption_binds_retries_but_never_authorizes_a_launch(tmp_path) -> None:
    api = FakeEc2()
    path = tmp_path / "state.json"
    adopted = Ec2Instance(
        instance_id="i-existing",
        state="running",
        tags={CELL_TAG: "cell-a", GENERATION_TAG: "1", FENCE_TAG: "fence-1"},
    )
    api.instances[adopted.instance_id] = adopted
    original = desired(user_data="private-bootstrap-material")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(path)), api=api)
    assert driver.apply_capacity("cell-a", original, context("apply")).state is CapacityStatus.HEALTHY
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(path)), api=api)
    for changed in ({"zone": "us-east-1b"}, {"subnet_id": "subnet-other"}, {"image_id": "ami-other"}):
        for key in ("apply", "retry"):
            with pytest.raises(CapacityProviderError) as refused:
                replay.apply_capacity("cell-a", {**original, **changed}, context(key))
            assert refused.value.code is CapacityProviderFailureCode.CONFIGURATION
    assert replay.state.get("cell-a").zone == original["zone"]
    assert replay.apply_capacity("cell-a", original, context("retry")).state is CapacityStatus.HEALTHY
    api.instances.clear()
    with pytest.raises(CapacityProviderError) as refused:
        replay.apply_capacity("cell-a", original, context("hidden"))
    assert refused.value.code is CapacityProviderFailureCode.CONFIGURATION
    assert not api.launches and not api.terminated
    assert "private-bootstrap-material" not in path.read_text()


@pytest.mark.parametrize("has_owner", [False, True])
def test_legacy_adoption_checks_known_placement_before_binding_a_request(driver, has_owner) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply"))

    def downgrade(record):
        if has_owner:
            record.metadata["aws_launch_owner"].pop("request_sha256")
        else:
            record.metadata.pop("aws_launch_owner")
            record.metadata.pop("aws_launch_instance_ids")

    with driver.state.exclusive():
        driver.state.mutate_record("cell-a", downgrade)
    iid, hidden = driver.api.instances.popitem()
    with pytest.raises(CapacityProviderError) as refused:
        driver.apply_capacity("cell-a", desired(), context("hidden"))
    assert refused.value.code is CapacityProviderFailureCode.CONFIGURATION
    driver.api.instances[iid] = hidden
    for changed in (desired(zone="us-east-1b"), desired(region="us-west-2"), desired(instance_type="m6i.xlarge")):
        with pytest.raises(CapacityProviderError) as refused:
            driver.apply_capacity("cell-a", changed, context("retry"))
        assert refused.value.code is CapacityProviderFailureCode.CONFIGURATION
    assert driver.apply_capacity("cell-a", desired(), context("retry")).state is CapacityStatus.HEALTHY
    with pytest.raises(CapacityProviderError):
        driver.apply_capacity("cell-a", desired(subnet_id="subnet-other"), context("retry"))
    assert len(driver.api.launches) == 1 and not driver.api.terminated


def test_a_cell_whose_instance_vanished_waits_rather_than_reporting_health(driver) -> None:
    """Publishing an endpoint for capacity that is not there is the failure."""

    driver.apply_capacity("cell-a", desired(), context("apply-1"))
    driver.api.instances.clear()

    observation = driver.observe("cell-a")

    assert observation.state is CapacityStatus.WAITING
    assert observation.execution_endpoint is None


def test_a_spot_reclamation_is_reported_as_a_preemption(driver) -> None:
    """Mapped onto the outcome the fleet already reasons about.

    The preemption budget, the retry accounting and the belief model then work
    unchanged, which is most of the value of building against the boundary
    instead of beside it.
    """

    driver.apply_capacity("cell-a", desired(capacity_class="spot"), context("apply-1"))
    instance_id = next(iter(driver.api.instances))
    current = driver.api.instances[instance_id]
    driver.api.instances[instance_id] = Ec2Instance(
        instance_id=current.instance_id,
        state="running",
        tags=current.tags,
        private_ip=current.private_ip,
        spot_interruption="instance-terminated-by-price",
    )

    observation = driver.observe("cell-a")

    assert observation.metadata["preemption_reason"] == "instance-terminated-by-price"


# --------------------------------------------------------------------------- release


def test_release_terminates_the_instance_before_forgetting_it(driver) -> None:
    """The other order abandons a billing machine if the process dies between."""

    driver.apply_capacity("cell-a", desired(), context("apply-1"))

    driver.release("cell-a", context("release-1"))

    assert driver.api.live_for("cell-a") == 0
    assert driver.state.get("cell-a") is None


def test_release_is_idempotent(driver) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply-1"))
    driver.release("cell-a", context("release-1"))

    observation = driver.release("cell-a", context("release-2"))

    assert observation.state is CapacityStatus.RELEASED


def test_a_stale_generation_cannot_release(driver) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply-1", generation=3, token="fence-3"))

    with pytest.raises(StaleMutationError):
        driver.release("cell-a", context("release-1", generation=2, token="fence-2"))

    assert driver.api.live_for("cell-a") == 1


def test_direct_legacy_release_fences_takeover_before_provider_calls(driver, monkeypatch) -> None:
    driver.apply_capacity("cell", desired(), context("launch"))
    driver.state.mutate_record("cell", lambda cur: cur.metadata.pop("aws_launch_owner"))
    (instance,) = driver.api.instances.values()
    driver.api.instances[instance.instance_id] = replace(instance, state="shutting-down")
    first = context("delete-2", generation=2, token="fence-2")
    takeover = context("delete-3", generation=3, token="fence-3")
    describe = driver.api.describe_instances
    fences = []

    def observe_fence(filters):
        record = driver.state.get("cell")
        fences.append((record.generation, record.fencing_token, record.metadata.get("aws_launch_owner")))
        return describe(filters)

    monkeypatch.setattr(driver.api, "describe_instances", observe_fence)
    for release in (first, takeover):
        with pytest.raises(CapacityProviderError) as pending:
            driver.release("cell", release)
        assert pending.value.retryable
        assert driver.state.get("cell").metadata["aws_pending_termination_ids"] == [instance.instance_id]

    with driver.api.failing(AssertionError("stale release reached EC2")):
        for stale in (first, replace(takeover, fencing_token="wrong")):
            with pytest.raises(StaleMutationError):
                driver.release("cell", stale)
    owner = {"generation": 1, "fencing_token": "fence-1"}
    assert fences == [(2, "fence-2", owner), (3, "fence-3", owner)]
    driver.api.instances[instance.instance_id] = replace(instance, state="terminated")
    assert driver.release("cell", takeover).state is CapacityStatus.RELEASED
    assert driver.state.cell_tombstone("cell")["aws_launch_owner"] == owner


@pytest.mark.parametrize("partial", [False, True])
def test_new_release_takes_over_denied_termination_without_changing_launch_ownership(tmp_path, monkeypatch, partial):
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell", desired(), context("apply"))
    (first,) = api.instances.values()
    extra = replace(first, instance_id="i-extra")
    api.instances[extra.instance_id] = extra
    owner = driver.state.get("cell").metadata["aws_launch_owner"]
    denied = context("delete-2", generation=2, token="fence-2")
    takeover = context("delete-3", generation=3, token="fence-3")

    def deny(ids):
        assert set(ids) == {first.instance_id, extra.instance_id}
        raise failure_for("UnauthorizedOperation", "TerminateInstances denied")

    with monkeypatch.context() as patch:
        patch.setattr(api, "terminate_instances", deny)
        with pytest.raises(CapacityProviderError, match="TerminateInstances denied") as error:
            driver.release("cell", denied)
        assert not error.value.retryable
    record = driver.state.get("cell")
    assert record.generation == 2 and record.metadata["aws_release_pending"]
    assert set(record.metadata["aws_pending_termination_ids"]) == {first.instance_id, extra.instance_id}
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    with pytest.raises(StaleMutationError):
        driver.release("cell", replace(denied, fencing_token="wrong"))
    foreign_tags = {**first.tags, GENERATION_TAG: "3", FENCE_TAG: takeover.fencing_token}
    api.instances["foreign"] = replace(first, instance_id="foreign", tags=foreign_tags)
    if partial:
        del api.instances[extra.instance_id]
        with pytest.raises(CapacityProviderError) as pending:
            driver.release("cell", takeover)
        assert pending.value.retryable
        record = driver.state.get("cell")
        assert (record.generation, record.fencing_token) == (3, "fence-3")
        assert record.metadata["aws_launch_owner"] == owner
        assert record.metadata["aws_pending_termination_ids"] == [extra.instance_id]
        api.instances[extra.instance_id] = extra
        for stale in (denied, replace(takeover, fencing_token="wrong")):
            with pytest.raises(StaleMutationError):
                driver.release("cell", stale)
        assert api.terminated == [first.instance_id]
    result = driver.release("cell", takeover)
    assert result.state is CapacityStatus.RELEASED and result.generation == takeover.generation
    assert api.terminated == [first.instance_id, extra.instance_id]
    assert driver.state.get("cell") is None
    assert driver.state.cell_tombstone("cell")["aws_launch_owner"] == owner


def test_replacing_capacity_reaps_only_the_previous_launch_before_starting_another(driver) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply-1"))
    first = next(iter(driver.api.instances.values()))
    foreign = replace(first, instance_id="foreign", tags={**first.tags, FENCE_TAG: "other"})
    driver.api.instances[foreign.instance_id] = foreign

    second = driver.apply_capacity("cell-a", desired(), context("apply-2", generation=2, token="fence-2"))
    assert driver.api.terminated == [first.instance_id]
    assert second.metadata["instance_id"] != first.instance_id
    driver.drain("cell-a", context("drain", generation=3, token="fence-3"))
    release = context("release", generation=4, token="fence-4")
    assert driver.release("cell-a", release).state is CapacityStatus.RELEASED
    assert driver.api.terminated == [first.instance_id, second.metadata["instance_id"]]
    assert driver.api.instances[foreign.instance_id] == foreign


@pytest.mark.parametrize("replace_first", [True, False])
def test_a_hidden_launch_cannot_be_replaced_or_forgotten(tmp_path, replace_first) -> None:
    class LostReply(FakeEc2):
        def run_instances(self, params):
            if self.launches:
                return super().run_instances(params)
            (self.late,) = super().run_instances(params)
            self.instances.clear()
            raise TimeoutError("reply lost")

    api = LostReply()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell-a", desired(), context("apply-1"))
    if replace_first:
        with pytest.raises(CapacityProviderError) as blocked:
            driver.apply_capacity("cell-a", desired(), context("apply-2", generation=2, token="fence-2"))
        assert blocked.value.retryable
        assert len(api.launches) == 1

    release = context("release", generation=3, token="fence-3")
    with pytest.raises(CapacityProviderError) as pending:
        driver.release("cell-a", release)
    assert pending.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and pending.value.retryable
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    record = replay.state.get("cell-a")
    assert record is not None and record.desired_state == "down" and record.generation == release.generation
    with pytest.raises(StaleMutationError):
        replay.apply_capacity("cell-a", desired(), context("apply-1"))
    with pytest.raises(CapacityProviderError):
        replay.apply_capacity("cell-a", desired(), context("apply-4", generation=4, token="fence-4"))
    assert len(api.launches) == 1
    foreign = replace(api.late, instance_id="foreign", tags={**api.late.tags, GENERATION_TAG: "2"})
    api.instances[foreign.instance_id] = foreign
    with pytest.raises(CapacityProviderError):
        replay.release("cell-a", release)
    api.instances[api.late.instance_id] = api.late
    with pytest.raises(StaleMutationError):
        replay.release("cell-a", replace(release, fencing_token="other"))
    with pytest.raises(StaleMutationError):
        replay.release("cell-a", replace(release, generation=4))
    assert not api.terminated
    assert replay.release("cell-a", release).state is CapacityStatus.RELEASED
    assert replay.release("cell-a", release).state is CapacityStatus.RELEASED
    assert api.terminated == [api.late.instance_id]
    assert replay.state.get("cell-a") is None


def test_an_apply_at_the_drain_fence_cannot_terminate_the_launch(driver) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply"))
    drain = context("drain", generation=2, token="fence-2")
    driver.drain("cell-a", drain)
    with pytest.raises(StaleMutationError):
        driver.apply_capacity("cell-a", desired(), replace(drain, idempotency_key="apply-2"))
    assert not driver.api.terminated
    assert driver.release("cell-a", replace(drain, idempotency_key="release")).state is CapacityStatus.RELEASED


def test_a_terminal_instance_is_positive_evidence_for_cleanup(driver) -> None:
    driver.apply_capacity("cell-a", desired(), context("apply"))
    instance = next(iter(driver.api.instances.values()))
    driver.api.instances[instance.instance_id] = replace(instance, state="terminated")
    assert driver.release("cell-a", context("release")).state is CapacityStatus.RELEASED
    assert not driver.api.terminated


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("initial_state", ["running", "shutting-down"])
def test_cleanup_waits_for_confirmed_termination_across_restarts(tmp_path, replacement, initial_state) -> None:
    class Delayed(FakeEc2):
        def terminate_instances(self, instance_ids):
            for iid in instance_ids:
                self.terminated.append(iid)
                self.instances[iid] = replace(self.instances[iid], state="shutting-down")

    api = Delayed()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    api.instances[first.instance_id] = replace(first, state=initial_state)
    foreign = replace(first, instance_id="foreign", tags={**first.tags, FENCE_TAG: "other"})
    api.instances[foreign.instance_id] = foreign
    driver.drain("cell-a", context("drain", generation=2, token="fence-2"))
    next_fence = context("cleanup", generation=3, token="fence-3")

    def cleanup():
        replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
        if replacement:
            return replay.apply_capacity("cell-a", desired(), next_fence)
        return replay.release("cell-a", next_fence)

    for _ in range(2):
        with pytest.raises(CapacityProviderError) as pending:
            cleanup()
        assert pending.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and pending.value.retryable
        assert len(api.launches) == 1
        assert driver.state.get("cell-a") is not None
        assert api.terminated == ([first.instance_id] if initial_state == "running" else [])
    api.instances[first.instance_id] = replace(first, state="terminated")
    assert cleanup().state is (CapacityStatus.HEALTHY if replacement else CapacityStatus.RELEASED)
    assert api.instances[foreign.instance_id] == foreign


@pytest.mark.parametrize("replacement", [False, True])
def test_a_partial_describe_cannot_settle_another_instances_termination(tmp_path, replacement) -> None:
    class Partial(FakeEc2):
        def terminate_instances(self, instance_ids):
            super().terminate_instances(instance_ids)
            if "second" in instance_ids:
                self.hidden = self.instances.pop("second")

    api = Partial()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    api.instances["second"] = replace(first, instance_id="second")
    next_fence = context("cleanup", generation=2, token="fence-2")

    def cleanup():
        replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
        if replacement:
            return replay.apply_capacity("cell-a", desired(), next_fence)
        return replay.release("cell-a", next_fence)

    for _ in range(2):
        with pytest.raises(CapacityProviderError) as pending:
            cleanup()
        assert pending.value.retryable
        assert api.terminated == [first.instance_id, "second"] and len(api.launches) == 1
    # Confirmations need not all arrive on the same page or in the same attempt.
    api.instances = {"second": api.hidden}
    assert cleanup().state is (CapacityStatus.HEALTHY if replacement else CapacityStatus.RELEASED)


def test_pending_replacement_remembers_an_instance_seen_only_by_reconcile(tmp_path) -> None:
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    api.instances[first.instance_id] = replace(first, state="shutting-down")
    replacement = context("replace", generation=2, token="fence-2")
    with pytest.raises(CapacityProviderError) as pending:
        driver.apply_capacity("cell-a", desired(), replacement)
    assert pending.value.retryable

    second = replace(first, instance_id="second")
    api.instances = {second.instance_id: second}
    assert driver.reconcile("cell-a", context("reconcile")).metadata["instance_id"] == second.instance_id
    api.instances = {first.instance_id: replace(first, state="terminated")}
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    with pytest.raises(CapacityProviderError) as pending:
        replay.apply_capacity("cell-a", desired(), replacement)
    assert pending.value.retryable and len(api.launches) == 1

    # The first confirmation remains conclusive even when only the second ID is visible.
    api.instances = {second.instance_id: second}
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    assert replay.apply_capacity("cell-a", desired(), replacement).state is CapacityStatus.HEALTHY
    assert api.terminated == [second.instance_id] and len(api.launches) == 2


@pytest.mark.parametrize("replacement", [False, True])
def test_reconcile_retains_every_new_owned_id_across_partial_cleanup_and_restart(tmp_path, replacement) -> None:
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    cleanup = context("cleanup", generation=2, token="fence-2")
    if replacement:
        api.instances[first.instance_id] = replace(first, state="shutting-down")
        with pytest.raises(CapacityProviderError):
            driver.apply_capacity("cell-a", desired(), cleanup)
    second = replace(first, instance_id="second")
    third = replace(first, instance_id="third")
    foreign = replace(first, instance_id="foreign", tags={**first.tags, FENCE_TAG: "other"})
    api.instances = {i.instance_id: i for i in (second, third, foreign)}
    assert driver.reconcile("cell-a", context("reconcile")).metadata["instance_id"] == second.instance_id

    def retry():
        replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
        if replacement:
            return replay.apply_capacity("cell-a", desired(), cleanup)
        return replay.release("cell-a", cleanup)

    for confirmed in (first, second):
        api.instances = {confirmed.instance_id: replace(confirmed, state="terminated")}
        with pytest.raises(CapacityProviderError) as pending:
            retry()
        assert pending.value.retryable and len(api.launches) == 1
    api.instances = {third.instance_id: third}
    assert retry().state is (CapacityStatus.HEALTHY if replacement else CapacityStatus.RELEASED)
    assert api.terminated == [third.instance_id]


@pytest.mark.parametrize("operation", ["reconcile", "apply"])
def test_spot_lookup_failure_cannot_lose_owned_ids_before_replacement(tmp_path, monkeypatch, operation) -> None:
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    second = replace(first, instance_id="second")
    api.instances[second.instance_id] = second

    def fail_lookup(ids):
        assert ids == [first.instance_id]
        raise TimeoutError("spot lookup failed")

    with monkeypatch.context() as patch:
        patch.setattr(api, "describe_spot_instance_requests", fail_lookup)
        with pytest.raises(TimeoutError, match="spot lookup failed"):
            if operation == "apply":
                driver.apply_capacity("cell-a", desired(), context("retry"))
            else:
                driver.reconcile("cell-a", context("reconcile"))

    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    replacement = context("replacement", generation=2, token="fence-2")
    api.instances[first.instance_id] = replace(first, state="terminated")
    with monkeypatch.context() as patch:
        patch.setattr(api, "describe_instances", lambda filters: [api.instances[first.instance_id]])
        with pytest.raises(CapacityProviderError) as pending:
            replay.apply_capacity("cell-a", desired(), replacement)
    assert pending.value.retryable and len(api.launches) == 1 and not api.terminated
    assert replay.apply_capacity("cell-a", desired(), replacement).state is CapacityStatus.HEALTHY
    assert api.terminated == [second.instance_id]


@pytest.mark.parametrize("reconcile", [False, True])
def test_another_terminal_id_is_not_confirmation_for_a_hidden_known_launch(driver, reconcile) -> None:
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = driver.api.instances.values()
    driver.api.instances = {"other": replace(first, instance_id="other", state="terminated")}
    if reconcile:
        driver.reconcile("cell-a", context("reconcile"))
    with pytest.raises(CapacityProviderError) as pending:
        driver.release("cell-a", context("release"))
    assert pending.value.retryable and not driver.api.terminated
    driver.api.instances[first.instance_id] = first
    assert driver.release("cell-a", context("release")).state is CapacityStatus.RELEASED
    assert driver.api.terminated == [first.instance_id]


@pytest.mark.parametrize("remove", [False, True])
def test_observation_cannot_write_into_a_released_or_replaced_cell(driver, monkeypatch, remove) -> None:
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = driver.api.instances.values()
    describe = driver.api.describe_instances

    def race(filters):
        monkeypatch.setattr(driver.api, "describe_instances", describe)
        driver.release("cell-a", context("release", generation=2, token="fence-2"))
        if not remove:
            driver.apply_capacity("cell-a", desired(), context("next", generation=3, token="fence-3"))
        return [first, replace(first, instance_id="late")]

    monkeypatch.setattr(driver.api, "describe_instances", race)
    with pytest.raises(StaleMutationError):
        driver.observe("cell-a")
    current = driver.state.get("cell-a")
    if remove:
        assert current is None
    else:
        assert current.generation == 3
        assert current.metadata["aws_launch_instance_ids"] == [current.metadata["aws_instance_id"]]
    assert driver.api.terminated == [first.instance_id]


def test_observation_of_known_or_unrelated_ids_needs_no_write(driver, monkeypatch) -> None:
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = driver.api.instances.values()
    driver.api.instances["foreign"] = replace(first, instance_id="foreign", tags={**first.tags, FENCE_TAG: "other"})
    driver.api.instances["gone"] = replace(first, instance_id="gone", state="terminated")
    monkeypatch.setattr(driver.state, "exclusive", lambda: pytest.fail("unexpected write lease"))
    driver.observe("cell-a")
    assert not driver.api.terminated and len(driver.api.launches) == 1


@pytest.mark.parametrize("phase", ["up", "second-page", "drain", "legacy-drain", "release"])
def test_observation_retains_unselected_owned_instances_across_restart(tmp_path, monkeypatch, phase) -> None:
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    cleanup = context("cleanup", generation=2, token="fence-2")
    if phase == "release":
        api.instances[first.instance_id] = replace(first, state="shutting-down")
        with pytest.raises(CapacityProviderError):
            driver.release("cell-a", cleanup)
    second = replace(first, instance_id="second")
    third = replace(first, instance_id="third", state="shutting-down")
    foreign = replace(first, instance_id="foreign", tags={**first.tags, FENCE_TAG: "other"})
    api.instances.update({i.instance_id: i for i in (second, third, foreign)})
    if phase == "legacy-drain":
        driver.state.mutate_record("cell-a", lambda cur: cur.metadata.pop("aws_launch_owner"))
    if phase == "second-page":
        describe = api.describe_instances

        def partial(filters):
            monkeypatch.setattr(api, "describe_instances", describe)
            return [first]

        monkeypatch.setattr(api, "describe_instances", partial)
    if phase in ("drain", "legacy-drain"):
        driver.drain("cell-a", cleanup)
    else:
        driver.observe("cell-a")
    assert not api.terminated and len(api.launches) == 1
    for confirmed in (first, third):
        api.instances = {confirmed.instance_id: replace(confirmed, state="terminated")}
        with pytest.raises(CapacityProviderError) as pending:
            AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api).release("cell-a", cleanup)
        assert pending.value.retryable
    api.instances = {second.instance_id: second}
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    assert replay.release("cell-a", cleanup).state is CapacityStatus.RELEASED
    assert api.terminated == [second.instance_id]


@pytest.mark.parametrize("pending", [False, True])
def test_drain_cannot_erase_late_release_evidence(tmp_path, monkeypatch, pending) -> None:
    api = FakeEc2()
    uri = str(tmp_path / "state.json")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = api.instances.values()
    release = context("release", generation=2, token="fence-2")
    driver.release("cell-a", release)
    clean = driver.state.cell_tombstone("cell-a")
    assert clean and "aws_launch_owner" in clean and "aws_pending_termination_ids" not in clean
    late = replace(first, instance_id="late", state="pending")

    def hide_on_terminate(instance_ids):
        api.terminated.extend(instance_ids)
        api.instances.clear()

    monkeypatch.setattr(api, "terminate_instances", hide_on_terminate)

    def discover_late(current):
        api.instances = {late.instance_id: late}
        with pytest.raises(CapacityProviderError):
            current.release("cell-a", release)
        assert api.terminated == [first.instance_id, late.instance_id]

    if pending:
        discover_late(driver)
    api.instances.clear()
    next_fence = context("next", generation=3, token="fence-3")
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    before = driver.state.cell_tombstone("cell-a")
    for fence in (release, next_fence):
        with pytest.raises(StaleMutationError):
            driver.drain("cell-a", fence)
        assert driver.state.cell_tombstone("cell-a") == before
    replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    if not pending:
        # The late launch was still invisible when drain saw a clean tombstone.
        # Once discovered, even a subsequent empty describe cannot settle it.
        discover_late(replay)
        replay = AwsEc2CapacityDriver(FleetStateStore.from_uri(uri), api=api)
    with pytest.raises(CapacityProviderError):
        replay.release("cell-a", release)
    with pytest.raises(CapacityProviderError):
        replay.apply_capacity("cell-a", desired(), next_fence)
    api.instances = {late.instance_id: replace(late, state="terminated")}
    assert replay.release("cell-a", release).state is CapacityStatus.RELEASED
    assert api.terminated == [first.instance_id, late.instance_id]


def test_release_replay_remembers_a_late_termination_even_when_describe_goes_empty(driver, monkeypatch) -> None:
    driver.apply_capacity("cell-a", desired(), context("launch"))
    (first,) = driver.api.instances.values()
    release = context("release", generation=2, token="fence-2")
    assert driver.release("cell-a", release).state is CapacityStatus.RELEASED
    late = replace(first, instance_id="second")
    driver.api.instances = {late.instance_id: late}

    def hide(instance_ids):
        assert instance_ids == [late.instance_id]
        driver.api.instances.clear()

    monkeypatch.setattr(driver.api, "terminate_instances", hide)
    for _ in range(2):
        with pytest.raises(CapacityProviderError) as pending:
            driver.release("cell-a", release)
        assert pending.value.retryable
    with pytest.raises(CapacityProviderError):
        driver.apply_capacity("cell-a", desired(), context("next", generation=3, token="fence-3"))
    driver.api.instances[late.instance_id] = replace(late, state="terminated")
    assert driver.release("cell-a", release).state is CapacityStatus.RELEASED
    driver.api.instances.clear()
    assert driver.release("cell-a", release).state is CapacityStatus.RELEASED


def test_a_refused_retry_does_not_disprove_a_hidden_launch(driver, monkeypatch) -> None:
    launch = driver.api.run_instances

    def lose_then_refuse(params):
        if driver.api.launches:
            raise failure_for("InsufficientInstanceCapacity", "stockout")
        launch(params)
        raise TimeoutError("reply lost")

    monkeypatch.setattr(driver.api, "run_instances", lose_then_refuse)
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell-a", desired(), context("launch"))
    iid, hidden = driver.api.instances.popitem()
    with pytest.raises(CapacityProviderError) as refused:
        driver.apply_capacity("cell-a", desired(), context("retry"))
    assert refused.value.code is CapacityProviderFailureCode.STOCKOUT
    with pytest.raises(CapacityProviderError) as pending:
        driver.release("cell-a", context("release"))
    assert pending.value.retryable
    driver.api.instances[iid] = hidden
    assert driver.release("cell-a", context("release")).state is CapacityStatus.RELEASED
    assert driver.api.terminated == [iid]


def test_a_definitive_launch_refusal_does_not_leave_an_inconclusive_create(driver, monkeypatch) -> None:
    def reject(params):
        raise failure_for("InsufficientInstanceCapacity", "stockout")

    monkeypatch.setattr(driver.api, "run_instances", reject)
    with pytest.raises(CapacityProviderError) as refused:
        driver.apply_capacity("cell-a", desired(), context("apply"))
    assert refused.value.code is CapacityProviderFailureCode.STOCKOUT
    assert driver.release("cell-a", context("release")).state is CapacityStatus.RELEASED


# --------------------------------------------------------------------------- refusing a bad document


@pytest.mark.parametrize(
    ("field", "value"),
    [("image_id", ""), ("instance_type", ""), ("region", ""), ("capacity_class", "flex_start")],
)
def test_a_document_that_cannot_launch_is_refused_by_name(driver, field: str, value: str) -> None:
    """An operator reading their own fleet YAML beats one reading an AWS code."""

    with pytest.raises(ValueError, match=field.split("_")[0]):
        driver.apply_capacity("cell-a", desired(**{field: value}), context("apply-1"))


def test_the_driver_refuses_to_exist_without_a_client() -> None:
    """A driver that built its own client would read credentials at import."""

    with pytest.raises(ValueError, match="requires an EC2 API client"):
        AwsEc2CapacityDriver()


# --------------------------------------------------------------------------- reading EC2's answers


def test_an_error_code_nobody_has_reasoned_about_is_inconclusive() -> None:
    """The safe default: concluding "broken" strands a running instance."""

    assert failure_for("SomethingNewInvented", "x").code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE


def test_a_stockout_is_not_a_configuration_error() -> None:
    """One says the zone is empty and the other says the request is wrong."""

    assert failure_for("InsufficientInstanceCapacity", "x").code is CapacityProviderFailureCode.STOCKOUT
    assert failure_for("InvalidAMIID.NotFound", "x").code is CapacityProviderFailureCode.CONFIGURATION


def test_throttling_is_not_a_stockout() -> None:
    """A fleet that confuses them backs off from capacity that is there."""

    assert failure_for("RequestLimitExceeded", "x").code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE


def test_instances_parse_out_of_a_real_shaped_response() -> None:
    """Namespace-insensitive, because the namespace carries the API version."""

    document = """<?xml version="1.0"?>
    <DescribeInstancesResponse xmlns="http://ec2.amazonaws.com/doc/2016-11-15/">
      <reservationSet><item><instancesSet><item>
        <instanceId>i-abc</instanceId>
        <instanceState><code>16</code><name>running</name></instanceState>
        <privateIpAddress>10.0.0.4</privateIpAddress>
        <instanceType>m6i.large</instanceType>
        <placement><availabilityZone>us-east-1a</availabilityZone></placement>
        <tagSet><item><key>eyvan:cell</key><value>cell-a</value></item></tagSet>
      </item></instancesSet></item></reservationSet>
    </DescribeInstancesResponse>"""

    instances = parse_instances(document)

    assert len(instances) == 1
    assert instances[0].instance_id == "i-abc"
    assert instances[0].state == "running"
    assert instances[0].private_ip == "10.0.0.4"
    assert instances[0].availability_zone == "us-east-1a"
    assert instances[0].tags["eyvan:cell"] == "cell-a"


def test_an_unparseable_error_is_still_inconclusive() -> None:
    """ "AWS said something and we could not tell what" is not a conclusion."""

    code, message = parse_error("<html>502 Bad Gateway</html>")

    assert code == ""
    assert failure_for(code, message).code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE


def test_a_transport_failure_is_never_conclusive(driver) -> None:
    """The call may have launched something. Concluding otherwise abandons it."""

    with (
        driver.api.failing(
            CapacityProviderError("connection refused", code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE)
        ),
        pytest.raises(CapacityProviderError) as raised,
    ):
        driver.apply_capacity("cell-a", desired(), context("apply-1"))

    assert raised.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE


def test_a_marked_spot_instance_is_reported_as_a_preemption(tmp_path) -> None:
    """A reclamation notice becomes the typed PREEMPTED outcome, not a vanishing."""

    api = FakeEc2()
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(tmp_path / "state.json")), api=api)
    applied = driver.apply_capacity("cell-a", desired(), context("apply", generation=2, token="leader-2"))
    instance_id = applied.metadata["instance_id"]
    api.spot_statuses[instance_id] = "marked-for-termination"

    observation = driver.observe("cell-a")

    assert observation.failure_code is CapacityProviderFailureCode.PREEMPTED
    assert observation.metadata["preemption_reason"] == "marked-for-termination"


def test_an_unmarked_spot_instance_carries_no_preemption(tmp_path) -> None:
    api = FakeEc2()
    driver = AwsEc2CapacityDriver(FleetStateStore.from_uri(str(tmp_path / "state.json")), api=api)
    applied = driver.apply_capacity("cell-a", desired(), context("apply", generation=2, token="leader-2"))
    api.spot_statuses[applied.metadata["instance_id"]] = "fulfilled"

    observation = driver.observe("cell-a")

    assert "preemption_reason" not in observation.metadata


def test_spot_request_status_codes_are_parsed_from_the_query_response() -> None:
    from eyvan.capacity.providers.aws.api import parse_spot_instance_requests

    document = """<DescribeSpotInstanceRequestsResponse xmlns="http://ec2.amazonaws.com/doc/2016-11-15/">
      <spotInstanceRequestSet>
        <item>
          <instanceId>i-1</instanceId>
          <status><code>marked-for-termination</code></status>
        </item>
        <item>
          <instanceId>i-2</instanceId>
          <status><code>fulfilled</code></status>
        </item>
      </spotInstanceRequestSet>
    </DescribeSpotInstanceRequestsResponse>"""

    assert parse_spot_instance_requests(document) == {"i-1": "marked-for-termination", "i-2": "fulfilled"}


class _XmlResponse:
    """The two things the EC2 client reads off a response."""

    def __init__(self, text: str) -> None:
        self.status_code = 200
        self.text = text


class _RecordingClient:
    """The httpx seam HttpEc2Api posts through, holding the encoded body."""

    def __init__(self, document: str) -> None:
        self._document = document
        self.body: str | None = None

    def post(self, url: str, content: str | None = None, headers: tp.Mapping[str, str] | None = None) -> _XmlResponse:
        self.body = content
        return _XmlResponse(self._document)


def test_describe_spot_instance_requests_asks_about_the_instances_it_was_given() -> None:
    """DescribeSpotInstanceRequests has no InstanceId parameter.

    Sent anyway, the ids never reach EC2 and the call degrades to describing
    every spot request in the region. The action is keyed by spot request id,
    which this seam does not hold -- callers pass instance ids -- so the ids go
    as the action's documented ``instance-id`` filter instead.
    """

    document = """<DescribeSpotInstanceRequestsResponse xmlns="http://ec2.amazonaws.com/doc/2016-11-15/">
      <spotInstanceRequestSet><item>
        <instanceId>i-1</instanceId>
        <status><code>marked-for-termination</code></status>
      </item></spotInstanceRequestSet>
    </DescribeSpotInstanceRequestsResponse>"""
    client = _RecordingClient(document)
    api = HttpEc2Api(region="us-east-1", credentials=AwsCredentials("AKIDEXAMPLE", "example-secret"), client=client)

    statuses = api.describe_spot_instance_requests(["i-1"])

    assert statuses == {"i-1": "marked-for-termination"}
    body = client.body
    assert "Filter.1.Name=instance-id" in body
    assert "Filter.1.Value.1=i-1" in body
    assert "InstanceId.1=" not in body, "a bare InstanceId.N is not part of the action and is ignored"
