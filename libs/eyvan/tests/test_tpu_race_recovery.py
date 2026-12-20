# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise crash boundaries and name reuse through the REST and CLI entry points."""

import json
from dataclasses import replace
from itertools import count

import httpx
import pytest
from click.testing import CliRunner
from test_tpu_race import PROJECT, FakeQueue
from test_tpu_race_cleanup import FAST, NAME, RUN, ZONE

from eyvan.capacity.providers.gcp.tpu_race import RaceOutcome, TpuQueueRest, TpuRace, sweep_race
from eyvan.sdk.commands import race as command

PARENT = f"projects/{PROJECT}/locations/{ZONE}"
OP = f"{PARENT}/operations/create-123"


def rest(handler):
    return TpuQueueRest(token_source=lambda: "tok", transport=httpx.MockTransport(handler), sleep=lambda _: None)


@pytest.mark.parametrize("kind", ["queuedResources", "nodes"])
@pytest.mark.parametrize("failure", ["lost", 401, 429, 503])
def test_delete_rechecks_ownership_after_each_failed_attempt(kind, failure):
    calls = []

    def handler(request):
        path = request.url.path
        if path.endswith(f"/{kind}"):
            return httpx.Response(200, json={kind: [{"name": f"{PARENT}/{kind}/{NAME}"}]})
        if not path.endswith(f"/{kind}/{NAME}"):
            return httpx.Response(200, json={})
        calls.append(request.method)
        if request.method == "DELETE":
            if failure == "lost":
                raise httpx.ReadTimeout("lost response")
            return httpx.Response(failure, json={})
        owner = "foreign" if "DELETE" in calls else RUN
        return httpx.Response(200, json={"labels": {"eyvan-race": owner}, "state": {"state": "ACTIVE"}})

    result = sweep_race(rest(handler), project=PROJECT, zones=[ZONE], run_id=RUN, timing=FAST)
    assert calls.count("DELETE") == 1 and calls[-1] == "GET"
    assert not result.clean


@pytest.mark.parametrize("during_poll", [False, True])
@pytest.mark.parametrize("payload", [b"{", b"[]", b'{"error":{"code":7}}', b'{"done":"true","error":{"code":7}}'])
def test_malformed_success_cannot_prove_refusal_or_authorize_state_only_cleanup(payload, during_poll):
    deletes = []

    def handler(request):
        if request.method == "POST" and during_poll:
            return httpx.Response(200, json={"name": OP})
        if request.method == "POST" or "/operations/" in request.url.path:
            return httpx.Response(200, content=payload)
        if request.method == "DELETE":
            deletes.append(request.url.path)
            return httpx.Response(404, json={})
        if request.url.path.endswith(NAME):
            return httpx.Response(200, json={"state": {"state": "ACTIVE"}})
        return httpx.Response(200, json={})

    race = TpuRace(rest(handler), project=PROJECT, accelerator_type="v6e-8", zones=[ZONE], run_id=RUN, timing=FAST)
    report = race.run()
    assert not report.clean and report.zones[0].outcome is RaceOutcome.ERROR and not deletes


def test_receipt_records_intent_before_post_and_operation_before_poll(tmp_path):
    path = tmp_path / "race.json"
    snapshots = []

    class Capture(FakeQueue):
        def create(self, project, zone, name, body):
            snapshots.append(json.loads(path.read_text())["zones"][0])
            return super().create(project, zone, name, body)

        def operation(self, name):
            snapshots.append(json.loads(path.read_text())["zones"][0])
            return super().operation(name)

    api = Capture({ZONE: {"states": ["ACTIVE"]}})
    report = TpuRace(api, project=PROJECT, accelerator_type="v6e-8", timing=FAST, receipt=path, run_id=RUN).run()
    before, after = snapshots
    assert before["submitted"] and before["operation"] is None
    assert after["submitted"] and after["operation"] == f"{PARENT}/operations/op-{NAME}"
    assert report.clean


@pytest.mark.parametrize("phase", ["post", "poll", "settle"])
@pytest.mark.parametrize("metadata", [None, {}, {"target": f"{PARENT}/queuedResources/{NAME}"}])
def test_live_refusal_needs_the_requested_target(phase, metadata, tmp_path):
    refusal = {"name": OP, "done": True, "error": {"code": 7}}
    if metadata is not None:
        refusal["metadata"] = metadata

    class Refused(FakeQueue):
        def create(self, project, zone, name, body):
            return 200, refusal if phase == "post" else {"name": OP}

        def operation(self, name):
            assert name == OP
            return 200, refusal

    timing = replace(FAST, timeout_s=0) if phase == "settle" else FAST
    race = TpuRace(
        Refused({ZONE: {}}),
        project=PROJECT,
        accelerator_type="v6e-8",
        timing=timing,
        receipt=tmp_path / "race.json",
        run_id=RUN,
    )
    report = race.run()
    assert report.clean == bool(metadata)
    if not metadata:
        assert report.zones[0].cleanup == "create not settled"
        assert report.zones[0].outcome is not RaceOutcome.REFUSED


@pytest.mark.parametrize("restart", [True, False])
@pytest.mark.parametrize("disappears", ["before_delete", "on_delete", "after_rejection", "after_timeout"])
def test_a_transient_owned_sighting_is_not_confirmation_of_cleanup(restart, disappears, tmp_path):
    class Vanishing(FakeQueue):
        reads = 0

        def create(self, project, zone, name, body):
            return 200, {"name": OP}

        def operation(self, name):
            return 200, {"name": OP, "done": False}

        def get(self, project, zone, name):
            self.reads += 1
            if self.reads <= (1 if disappears == "before_delete" else 2):
                return 200, {"labels": {"eyvan-race": RUN}}
            return 404, {}

        def delete(self, project, zone, name):
            self.refused_deletes.append((zone, name))
            if disappears == "after_timeout":
                raise TimeoutError("reply lost")
            return (404 if disappears == "on_delete" else 503), {}

    api = Vanishing({ZONE: {}})
    if restart:
        result = sweep_race(api, project=PROJECT, zones=[ZONE], run_id=RUN, pending={ZONE: OP}, timing=FAST)
        assert result.unreadable.get(ZONE) == "create not settled"
    else:
        # Exercise the next ownership read, not a wall-clock timeout if the
        # test process is descheduled during the lost-response retry delay.
        race = TpuRace(
            api,
            project=PROJECT,
            accelerator_type="v6e-8",
            timing=replace(FAST, timeout_s=0),
            clock=count(0.0, 0.001).__next__,
            receipt=tmp_path / "race.json",
            run_id=RUN,
        )
        result = race.run()
        assert result.zones[0].cleanup == "create not settled"
    assert not result.clean
    assert api.refused_deletes == ([] if disappears == "before_delete" else [(ZONE, NAME)])


@pytest.mark.parametrize("operation", [None, OP])
def test_restarted_sweep_requires_evidence_even_after_empty_listings(tmp_path, monkeypatch, operation):
    path = tmp_path / "race.json"
    polls = []

    class Pending(FakeQueue):
        def create(self, project, zone, name, body):
            self.body = body
            if operation is None:
                raise TimeoutError("lost POST")
            return 200, {"name": operation}

        def operation(self, name):
            polls.append(name)
            return 200, {"name": name, "done": False}

    api = Pending({ZONE: {}})
    timing = replace(FAST, timeout_s=0)
    report = TpuRace(api, project=PROJECT, accelerator_type="v6e-8", timing=timing, receipt=path, run_id=RUN).run()
    assert not report.clean
    polls.clear()
    monkeypatch.setattr(command, "_api_factory", lambda account: api)
    args = ["sweep", RUN, "--receipt", str(path)]
    result = CliRunner().invoke(command.race, args)
    assert result.exit_code == 1 and not json.loads(result.stdout)["clean"]
    assert polls == ([] if operation is None else [OP])
    api.requests[ZONE, NAME] = {"body": api.body, "states": ["ACTIVE"], "refuse_deletes": 0}
    result = CliRunner().invoke(command.race, args)
    assert result.exit_code == 0 and json.loads(result.stdout)["clean"]
    assert api.deleted == [(ZONE, NAME)]


@pytest.mark.parametrize(
    ("patch", "args"),
    [
        ({"name": NAME + "-other"}, []),
        ({"zone": "us-west1-c"}, []),
        ({"operation": OP.replace(PROJECT, "other-project")}, []),
        ({"operation": OP.replace(ZONE, "us-west1-c")}, []),
        ({"operation": OP + "/../nodes"}, []),
        ({"operation": OP + "?alt=json"}, []),
        ({"operation": 2}, []),
        ({"submitted": "yes"}, []),
        ({"submitted": False}, []),
        ({"kept": "false"}, []),
        ({}, ["--project", "other-project"]),
        ({}, ["--zone", "us-west1-c"]),
        ({}, ["deadbeef"]),
    ],
)
def test_receipt_must_match_the_complete_target_before_provider_access(tmp_path, monkeypatch, patch, args):
    path = tmp_path / "race.json"
    zone = {"zone": ZONE, "name": NAME, "submitted": True, "operation": OP, **patch}
    path.write_text(json.dumps({"run_id": RUN, "project": PROJECT, "raced_zones": [ZONE], "zones": [zone]}))
    calls = []
    monkeypatch.setattr(command, "_api_factory", calls.append)
    result = CliRunner().invoke(command.race, ["sweep", *args, "--receipt", str(path)])
    assert result.exit_code == 2 and not calls


@pytest.mark.parametrize("kind", ["queuedResources", "nodes"])
def test_wrong_resource_in_ownership_read_does_not_authorize_delete(kind):
    deletes = []

    def handler(request):
        if request.method == "DELETE":
            deletes.append(request.url.path)
            return httpx.Response(404, json={})
        if request.url.path.endswith(kind):
            return httpx.Response(200, json={kind: [{"name": f"{PARENT}/{kind}/{NAME}"}]})
        if request.url.path.endswith(NAME):
            doc = {"name": f"{PARENT}/{kind}/{NAME}-other", "labels": {"eyvan-race": RUN}}
            return httpx.Response(200, json=doc)
        return httpx.Response(200, json={})

    result = sweep_race(rest(handler), project=PROJECT, zones=[ZONE], run_id=RUN, timing=FAST)
    assert not result.clean and not deletes


@pytest.mark.parametrize(
    ("patch", "confirmed"),
    [
        ({}, True),
        ({"name": OP + "-other"}, False),
        ({"metadata": {"target": f"{PARENT}/queuedResources/{NAME}-other"}}, False),
        ({"metadata": {}}, False),
        ({"done": "true"}, False),
        ({"error": {"code": 0}}, False),
        ({"error": {"code": 7, "message": []}}, False),
        ({"error": {"code": 7, "details": [None]}}, False),
        ({"error": {"code": 7, "details": [{"reason": "DENIED"}, "bad"]}}, False),
        ({"error": {"code": 7, "details": [{"reason": "DENIED"}]}}, True),
    ],
)
def test_only_a_matching_terminal_refusal_can_settle_absence(tmp_path, monkeypatch, patch, confirmed):
    path = tmp_path / "race.json"
    zone = {"zone": ZONE, "name": NAME, "submitted": True, "operation": OP}
    path.write_text(json.dumps({"run_id": RUN, "project": PROJECT, "zones": [zone]}))

    class Refused(FakeQueue):
        def operation(self, name):
            return 200, {
                "name": name,
                "done": True,
                "metadata": {"target": f"{PARENT}/queuedResources/{NAME}"},
                "error": {"code": 7},
                **patch,
            }

    monkeypatch.setattr(command, "_api_factory", lambda account: Refused({ZONE: {}}))
    result = CliRunner().invoke(command.race, ["sweep", "--receipt", str(path)])
    assert result.exit_code == (0 if confirmed else 1)
    assert json.loads(result.stdout)["clean"] is confirmed


@pytest.mark.parametrize("old", [{"outcome": "running"}, {"cleanup": "create not settled"}, {"accepted_after_s": 0}])
def test_default_legacy_receipt_retains_uncertainty(tmp_path, monkeypatch, old):
    from eyvan.capacity.providers.gcp import tpu_race

    monkeypatch.setattr(tpu_race, "RECEIPT_DIRECTORY", tmp_path)
    monkeypatch.setattr(command, "_api_factory", lambda account: FakeQueue({ZONE: {}}))
    row = {"zone": ZONE, "name": NAME, **old}
    path = tmp_path / f"{RUN}.json"
    path.write_text(json.dumps({"run_id": RUN, "project": PROJECT, "zones": [row]}))
    args = ["sweep", RUN, "--project", PROJECT]
    result = CliRunner().invoke(command.race, args)
    assert result.exit_code == 1 and ZONE in json.loads(result.stdout)["unreadable"]
    path.write_text("{")
    assert CliRunner().invoke(command.race, args).exit_code == 2
