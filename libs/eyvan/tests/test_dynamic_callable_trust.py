# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for dynamic per-project callable trust, wildcards, and loopback dev defaults."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from eyvan.config import EyvanSettings
from eyvan.records import (
    CallableExecution,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    Role,
    RoleGrant,
    WorkloadDefinition,
)
from eyvan.sdk.commands.doctor import CALLABLE_TRUST_CHECK, CheckStatus, DoctorCommandService
from eyvan.server.api.app import create_app
from eyvan.server.api.server_bind import ServerBindPolicy, is_loopback_public_url
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.callable_trust import CallableProjectTrustPolicy
from eyvan.server.service.errors import AuthorizationError


def test_callable_trust_policy_supports_wildcards_and_allow_all() -> None:
    assert CallableProjectTrustPolicy.allow_all().allows("acme", "research") is True
    assert CallableProjectTrustPolicy.from_projects(("*",)).allows("any-org", "any-proj") is True
    org_policy = CallableProjectTrustPolicy.from_projects(("acme/*",))
    assert org_policy.allows("acme", "research") is True
    assert org_policy.allows("acme", "evals") is True
    assert org_policy.allows("other", "research") is False
    assert is_loopback_public_url("http://127.0.0.1:8080") is True
    assert is_loopback_public_url("http://localhost:8080") is True
    assert is_loopback_public_url("https://eyvan.example.com") is False


def test_dynamic_project_callable_trust_takes_effect_without_restart(tmp_path: Path) -> None:
    """Registering a project with trusted_for_callables=True immediately unlocks callables."""

    async def _run() -> None:
        repository = InMemoryRepository()
        await repository.open()
        # Deny-by-default static policy (identical to a network-bound production plane).
        service = ControlPlaneService(repository, callable_trust=CallableProjectTrustPolicy())
        fleet_admin = Principal(subject="alice", grants=(RoleGrant(role=Role.FLEET_ADMIN),))
        org_admin = Principal(subject="org-lead", grants=(RoleGrant(role=Role.ORG_ADMIN, org_id="acme"),))
        operator = Principal(
            subject="runner",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id="acme", project_id="research"),),
        )
        pickled = WorkloadDefinition(
            name="callable-job",
            execution=CallableExecution(artifact_uri="gs://bucket/fn.pkl", sha256="a" * 64, python="3.13"),
        )

        # Denied initially.
        with pytest.raises(AuthorizationError, match="not trusted"):
            await service.submit_workload(
                operator, org_id="acme", project_id="research", spec=pickled, idempotency_key="deny-1"
            )

        await service.register_organization(
            fleet_admin,
            OrganizationRecord(id="acme", owner="alice", created_by="alice"),
            idempotency_key="org-1",
        )

        # An org admin cannot self-grant callable trust.
        with pytest.raises(AuthorizationError, match="manage_fleet"):
            await service.register_project(
                org_admin,
                ProjectRecord(
                    org_id="acme",
                    id="research",
                    owner="org-lead",
                    created_by="org-lead",
                    trusted_for_callables=True,
                ),
                idempotency_key="proj-deny-1",
            )

        # Fleet admin enables callable trust dynamically; submission succeeds immediately.
        await service.register_project(
            fleet_admin,
            ProjectRecord(
                org_id="acme",
                id="research",
                owner="alice",
                created_by="alice",
                trusted_for_callables=True,
            ),
            idempotency_key="proj-trust-1",
        )
        await service.authorize_callable_upload(operator, org_id="acme", project_id="research")
        workload, _ = await service.submit_workload(
            operator, org_id="acme", project_id="research", spec=pickled, idempotency_key="allow-1"
        )
        assert workload.org_id == "acme"
        assert workload.project_id == "research"

        # An org admin updating metadata while omitting trust preserves existing callable trust.
        updated, _ = await service.register_project(
            org_admin,
            ProjectRecord(
                org_id="acme",
                id="research",
                owner="org-lead",
                display_name="Research Team",
                created_by="org-lead",
            ),
            idempotency_key="proj-meta-update-1",
            preserve_callable_trust=True,
        )
        assert updated.trusted_for_callables is True
        assert updated.display_name == "Research Team"

        # Revoking trust blocks subsequent submissions immediately.
        await service.register_project(
            fleet_admin,
            ProjectRecord(
                org_id="acme",
                id="research",
                owner="alice",
                created_by="alice",
                trusted_for_callables=False,
            ),
            idempotency_key="proj-revoke-1",
        )
        with pytest.raises(AuthorizationError, match="not trusted"):
            await service.submit_workload(
                operator, org_id="acme", project_id="research", spec=pickled, idempotency_key="deny-2"
            )

    asyncio.run(_run())


def test_http_project_update_omitting_trust_preserves_existing_callable_trust(tmp_path: Path) -> None:
    """PUT /api/v1/organizations/{org}/projects/{project} without trusted_for_callables preserves trust."""

    settings = EyvanSettings(
        dev_auth_enabled=True,
        public_url="http://127.0.0.1:8080",
        artifact_store_uri=str(tmp_path / "artifacts"),
        trusted_callable_projects=("default/default",),
    )
    app = create_app(settings=settings, server_bind=ServerBindPolicy.from_host("127.0.0.1"))
    fleet_headers = {"X-Eyvan-User": "alice", "X-Eyvan-Roles": "fleet_admin"}
    org_headers = {"X-Eyvan-User": "org-lead", "X-Eyvan-Roles": "org_admin", "X-Eyvan-Org": "acme"}

    with TestClient(app) as client:
        assert (
            client.put(
                "/api/v1/organizations/acme",
                headers={**fleet_headers, "Idempotency-Key": "org-create"},
                json={"owner": "alice"},
            ).status_code
            == 200
        )
        trusted = client.put(
            "/api/v1/organizations/acme/projects/research",
            headers={**fleet_headers, "Idempotency-Key": "proj-trust"},
            json={"owner": "alice", "trusted_for_callables": True},
        )
        assert trusted.status_code == 200, trusted.text
        assert trusted.json()["trusted_for_callables"] is True

        # ORG_ADMIN updates display_name without sending trusted_for_callables: allowed & trust preserved.
        org_update = client.put(
            "/api/v1/organizations/acme/projects/research",
            headers={**org_headers, "Idempotency-Key": "proj-org-update"},
            json={"owner": "org-lead", "display_name": "Updated"},
        )
        assert org_update.status_code == 200, org_update.text
        assert org_update.json()["trusted_for_callables"] is True
        assert org_update.json()["display_name"] == "Updated"


@pytest.mark.parametrize("public_url", ("http://127.0.0.1:8080", "http://localhost:8080"))
def test_loopback_dev_plane_accepts_arbitrary_org_project_callables(tmp_path: Path, public_url: str) -> None:
    """Loopback development plane accepts callable uploads for custom org/project scopes."""

    payload = b"callable bytes"
    digest = hashlib.sha256(payload).hexdigest()
    settings = EyvanSettings(
        dev_auth_enabled=True,
        public_url=public_url,
        artifact_store_uri=str(tmp_path / "artifacts"),
    )
    app = create_app(settings=settings, server_bind=ServerBindPolicy.from_host("127.0.0.1"))
    with TestClient(app) as client:
        response = client.put(
            f"/api/v1/artifacts/callables/{digest}",
            params={"org_id": "acme", "project_id": "research"},
            headers={
                "X-Eyvan-User": "alice",
                "X-Eyvan-Roles": "fleet_admin",
                "X-Eyvan-Org": "acme",
                "X-Eyvan-Project": "research",
            },
            content=payload,
        )
        assert response.status_code == 200, response.text


def test_doctor_callable_trust_matches_create_app_narrowing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`eyvan doctor` reflects team_mode, non-loopback public_url, and explicit dev-auth disable."""

    for var in (
        "EYVAN_DEV_AUTH_ENABLED",
        "EYVAN_PUBLIC_URL",
        "EYVAN_TEAM_MODE",
        "EYVAN_TRUSTED_CALLABLE_PROJECTS",
    ):
        monkeypatch.delenv(var, raising=False)

    service = DoctorCommandService(session=None, server_bind_host="127.0.0.1")  # type: ignore[arg-type]

    default_check = service._callable_trust_check()
    assert default_check.name == CALLABLE_TRUST_CHECK
    assert default_check.status is CheckStatus.PASS
    assert "across all projects" in default_check.detail

    monkeypatch.setenv("EYVAN_PUBLIC_URL", "https://eyvan.example.com")
    narrowed = service._callable_trust_check()
    assert narrowed.status is CheckStatus.PASS
    assert "default project" in narrowed.detail

    monkeypatch.setenv("EYVAN_DEV_AUTH_ENABLED", "0")
    disabled_dev = service._callable_trust_check()
    assert disabled_dev.status is CheckStatus.WARN


def test_project_create_cli_sends_trusted_for_callables_flag() -> None:
    """`eyvan project create --trust-callables` sets trusted_for_callables; omitting leaves it None."""

    from eyvan.sdk.commands.tenancy import create_project

    captured: list[tuple[str, str, dict[str, object]]] = []

    class _Scope:
        org_id = "acme"

    class _FakeClient:
        def request(self, method: str, path: str, *, json: dict[str, object], **_kwargs: object) -> dict[str, object]:
            captured.append((method, path, json))
            return {"org_id": "acme", "id": "research", "trusted_for_callables": json["trusted_for_callables"]}

    class _FakeSession:
        client = _FakeClient()

        def workload_scope(self, *, org_id: str | None = None) -> _Scope:
            assert org_id == "acme"
            return _Scope()

    result = CliRunner().invoke(
        create_project,
        ["research", "--org", "acme", "--owner", "alice", "--trust-callables"],
        obj=_FakeSession(),
    )
    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    method, path, body = captured[0]
    assert method == "PUT"
    assert path == "/api/v1/organizations/acme/projects/research"
    assert body["trusted_for_callables"] is True

    captured.clear()
    omitted = CliRunner().invoke(
        create_project,
        ["research", "--org", "acme", "--owner", "alice"],
        obj=_FakeSession(),
    )
    assert omitted.exit_code == 0, omitted.output
    assert captured[0][2]["trusted_for_callables"] is None
