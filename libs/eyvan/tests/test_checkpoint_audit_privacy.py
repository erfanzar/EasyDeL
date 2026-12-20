# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checkpoint locations belong to recovery state, not public workload events."""

import json

import pytest
from test_checkpoint_retry_layout import _start
from test_reclaim import ADMIN, OPERATOR, FakeAgent, _running, _spec, _workload
from test_webhooks import _webhook
from test_workload_watches import _watch

from eyvan.records import PriorityBand, WorkloadState
from eyvan.server.controller.webhook_delivery import delivery_body

_URI = "gs://private-checkpoints/run-17/step-42?signature=sentinel-do-not-publish"


class _CheckpointAgent(FakeAgent):
    def checkpoint(self, cell_id, remote_id, request):
        observation = super().checkpoint(cell_id, remote_id, request)
        return observation.model_copy(update={"checkpoint_uri": _URI})


async def _public_payloads(repo, workload_id):
    async with repo.transaction() as tx:
        events = await tx.list_events(entity_type="workload", entity_id=workload_id, limit=1000)
    assert all("checkpoint_uri" not in event.payload for event in events)
    assert "sentinel-do-not-publish" not in json.dumps(delivery_body(_webhook(), events))
    return {event.action: event.payload for event in events}


@pytest.mark.parametrize("mode", ["manual", "reclaim", "priority"])
async def test_checkpoint_handoff_keeps_private_uri_and_watch_signals(mode):
    agent = _CheckpointAgent()
    repo, svc, controller, wl = await _running(agent, accelerator_type="v6e-8")
    query = await _watch(svc, wl, "workload.checkpoint_saved", "workload.preempted")
    if mode == "manual":
        await svc.checkpoint_workload(OPERATOR, wl.id, idempotency_key="save")
    elif mode == "reclaim":
        await svc.reclaim_workload(ADMIN, wl.id, idempotency_key="handoff", reason="next job")
    else:
        urgent, _ = await svc.submit_workload(
            OPERATOR,
            org_id=wl.org_id,
            project_id=wl.project_id,
            spec=_spec(checkpointable=False).model_copy(update={"priority_band": PriorityBand.PRODUCTION}),
            idempotency_key="urgent",
        )
        assert (await controller.reconcile_once()).preemptions[0].workload_id == urgent.id
    assert await controller.dispatch_outbox_once() == 1
    saved = await _workload(repo, wl.id)
    assert saved.checkpoint_uri == _URI
    page = await svc.list_alerts(OPERATOR, **query)
    assert "sentinel-do-not-publish" not in json.dumps(page)
    checkpoint, *queued = page["alerts"]
    assert "workload.checkpoint_saved" in checkpoint["signals"]
    if mode == "manual":
        assert saved.state is WorkloadState.RUNNING and not queued
    else:
        assert saved.state is WorkloadState.PENDING
        assert len(queued) == 1 and "workload.preempted" in queued[0]["signals"]
        if mode == "priority":
            async with repo.transaction() as tx:
                command = next(c for c in await tx.list_outbox() if c.topic == "workload.preempt")
            assert command.payload["checkpoint_uris"] == {wl.id: _URI}
            await svc.cancel_workload(OPERATOR, urgent.id, idempotency_key="cancel")
        await controller.reconcile_once()
        assert await controller.dispatch_outbox_once() == 1
        assert agent.submissions[-1][1].spec["environment"]["EYVAN_RESUME_CHECKPOINT_URI"] == _URI

    payloads = await _public_payloads(repo, wl.id)
    if mode == "manual":
        assert payloads["workload.checkpoint_completed"]["checkpoint_recorded"] is True
    elif mode == "reclaim":
        assert payloads["workload.reclaim_checkpointed"]["checkpoint_recorded"] is True
        assert payloads["workload.reclaimed"]["checkpoint_recorded"] is True
        assert payloads["workload.reclaimed"]["released_lease_ids"] == [wl.lease_id]
        assert payloads["workload.reclaimed"]["provider_preempted"] is True
    else:
        assert payloads["workload.preempted"]["checkpoint_recorded"] is True
        assert payloads["workload.preempted"]["released_lease_id"] == wl.lease_id


@pytest.mark.parametrize("uri", [None, _URI], ids=["cold", "carried"])
async def test_failure_retry_audits_checkpoint_presence_not_location(uri):
    controller, _, wid = await _start((1,), initial_uri=uri)
    queued, lease, _ = await controller.service.settle_failed_workload(ADMIN, wid)
    assert queued.checkpoint_uri == uri
    payloads = await _public_payloads(controller.repository, wid)
    retry = payloads["workload.failure_retry_queued"]
    assert retry["checkpoint_recorded"] is bool(uri)
    assert retry["released_lease_ids"] == [lease.id]
