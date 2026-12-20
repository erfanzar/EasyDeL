# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Credential-returning and guard-bypassing operations must not reach the MCP transport."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import Request

from eyvan.config import EyvanSettings
from eyvan.server.api import mcp_api_bridge as bridge
from eyvan.server.api.app import create_app

DEPLOYMENTS = "/api/v1/inference/deployments"
WEBHOOKS = "/api/v1/webhooks"


def test_sensitive_operations_are_absent_and_refused_before_dispatch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = EyvanSettings(team_mode=True, dev_auth_enabled=True, artifact_token_key="k" * 32)
    app = create_app(settings=settings, gateway_internal_token="g" * 32)
    headers = [(b"x-eyvan-user", b"root"), (b"x-eyvan-roles", b"fleet_admin")]
    request = Request({"type": "http", "app": app, "headers": headers})
    listed = {(op.method, op.path) for op in bridge.catalogue(app).operations}
    assert ("GET", DEPLOYMENTS) in listed
    assert bridge.resolve(app, "GET", DEPLOYMENTS).read_only

    async def unexpected_dispatch(*args, **kwargs):
        pytest.fail("a restricted operation reached the transport")

    monkeypatch.setattr(httpx.ASGITransport, "handle_async_request", unexpected_dispatch)
    for method, template in (
        ("POST", DEPLOYMENTS),
        ("POST", DEPLOYMENTS + "/{deployment_id}/api-key/reveal"),
        ("POST", DEPLOYMENTS + "/{deployment_id}/api-key/rotate"),
        ("PATCH", DEPLOYMENTS + "/{deployment_id}"),
        ("DELETE", DEPLOYMENTS + "/{deployment_id}"),
        ("POST", DEPLOYMENTS + "/{deployment_id}/scale"),
        ("POST", DEPLOYMENTS + "/{deployment_id}/pause"),
        ("POST", DEPLOYMENTS + "/{deployment_id}/resume"),
        ("POST", DEPLOYMENTS + "/{deployment_id}/replicas/{replica_id}/drain"),
        ("POST", WEBHOOKS),  # echoes the signing secret
        ("GET", WEBHOOKS),  # receiver URLs can contain path or query credentials
        ("DELETE", WEBHOOKS + "/{webhook_id}"),
        ("POST", "/api/v1/workloads/{workload_id}/checkpoint"),
        ("POST", "/api/v1/workloads/{workload_id}/retry"),
        ("POST", "/api/v1/team/tokens"),
        ("POST", "/api/v1/team/invites"),
        ("POST", "/api/v1/team/requests/{request_id}/resolve"),
        ("GET", "/api/v1/internal/gateway/snapshot"),
        ("GET", "/api/v1/inference/replicas/{workload_id}/runtime-config"),
    ):
        assert (method, template) not in listed
        path = template.format(
            deployment_id="dep_123", replica_id="rep_123", workload_id="wl_123", webhook_id="wh_123", request_id="req_1"
        )
        with pytest.raises(bridge.ApiBridgeError) as caught:
            asyncio.run(bridge.dispatch(request, method=method, path=path, dev_auth=True))
        assert (caught.value.status, caught.value.kind) == (403, "Refused")
