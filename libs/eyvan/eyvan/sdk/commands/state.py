# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed dependencies and value objects shared by Eyvan CLI commands."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from pathlib import Path

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.fleet_config import validate_fleet_name
from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.contexts import (
    DEFAULT_ORG_ID,
    DEFAULT_PROJECT_ID,
    EyvanContext,
    EyvanContextConfig,
    FileContextStore,
)

_Params: tp.TypeAlias = tp.Mapping[str, str | int | float | bool | None] | None
_Headers: tp.TypeAlias = tp.Mapping[str, str] | None


class ApiClient(tp.Protocol):
    """Minimal control-plane transport required by CLI commands."""

    def request(
        self, method: str, path: str, *, params: _Params = None, json: JsonObject | None = None, headers: _Headers = None
    ) -> JsonValue: ...
    def request_text(self, method: str, path: str, *, params: _Params = None, headers: _Headers = None) -> str: ...
    def replace_identity_headers(self, headers: tp.Mapping[str, str]) -> None: ...
    def request_bytes(
        self, method: str, path: str, *, params: _Params = None, headers: _Headers = None
    ) -> tuple[bytes, str]: ...
    def stream_lines(
        self, method: str, path: str, *, params: _Params = None, headers: _Headers = None, json: JsonObject | None = None
    ) -> tp.Iterator[str]: ...


ApiClientFactory: tp.TypeAlias = tp.Callable[[str, tp.Mapping[str, str]], ApiClient]


@dataclass(frozen=True, slots=True)
class ContextOverrides:
    """Explicit CLI or environment values that outrank persisted context."""

    base_url: str | None = None
    org_id: str | None = None
    project_id: str | None = None


@dataclass(frozen=True, slots=True)
class WorkloadScope:
    """Logical authorization scope for one workload submission."""

    org_id: str
    project_id: str


@dataclass(frozen=True, slots=True)
class RunTarget:
    """Resolved fleet and pool selected by a shorthand or explicit target."""

    fleet: str
    pool: str

    @staticmethod
    def split(value: str) -> tuple[str | None, str]:
        """Validate the selector without turning an implicit fleet into an explicit one."""

        parts = value.split("/")
        if len(parts) == 1 and parts[0]:
            fleet = None
            pool = parts[0]
        elif len(parts) == 2 and all(parts):
            fleet, pool = parts
        else:
            raise ValueError("run target must be TYPE or FLEET/TYPE")
        try:
            if fleet is not None:
                validate_fleet_name(fleet)
            validate_fleet_name(pool)
        except ValueError as exc:
            raise ValueError(f"invalid run target: {exc}") from exc
        return fleet, pool

    @classmethod
    def parse(cls, value: str, *, default_fleet: str | None = None) -> RunTarget:
        fleet, pool = cls.split(value)
        if fleet is None:
            if default_fleet is None:
                raise ValueError("run target must be TYPE or FLEET/TYPE")
            fleet = default_fleet
            validate_fleet_name(fleet)
        return cls(fleet=fleet, pool=pool)


@dataclass(slots=True)
class CliSession:
    """All typed state and dependencies available to one CLI invocation."""

    client: ApiClient
    identity: ClientIdentity
    context_store: FileContextStore
    context_config: EyvanContextConfig
    base_url: str
    org_id: str | None
    project_id: str | None
    overrides: ContextOverrides
    client_factory: ApiClientFactory | None = None

    @property
    def active_context(self) -> EyvanContext | None:
        return self.context_config.active

    @property
    def autoscale_cache_dir(self) -> Path | None:
        active = self.active_context
        return None if active is None or active.autoscale_cache_dir is None else Path(active.autoscale_cache_dir)

    def workload_scope(self, *, org_id: str | None = None, project_id: str | None = None) -> WorkloadScope:
        return WorkloadScope(
            org_id=org_id or self.org_id or DEFAULT_ORG_ID,
            project_id=project_id or self.project_id or DEFAULT_PROJECT_ID,
        )

    def workload_headers(self, scope: WorkloadScope) -> dict[str, str]:
        if self.identity.token is not None or self.identity.dev_user is None:
            return {}
        return ClientIdentity(
            dev_user=self.identity.dev_user,
            dev_org=scope.org_id,
            dev_project=scope.project_id,
            dev_roles=self.identity.dev_roles,
            local_development_credential=self.identity.local_development_credential,
        ).headers()

    def replace_identity(self, identity: ClientIdentity) -> None:
        self.client.replace_identity_headers(identity.headers())
        self.identity = identity

    def _resolve_dev_identity(self, endpoint: tp.Any) -> ClientIdentity:
        from eyvan.sdk.client.identity import resolve_control_plane_identity

        return resolve_control_plane_identity(
            endpoint,
            token=self.identity.token,
            dev_user=self.identity.dev_user,
            dev_org=self.identity.dev_org,
            dev_project=self.identity.dev_project,
            dev_roles=self.identity.dev_roles,
        )

    def refresh_loopback_identity(self) -> None:
        """Re-resolve local development credential after a loopback plane starts."""

        if self.identity.token is not None or self.identity.local_development_credential is not None:
            return
        from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

        endpoint = ControlPlaneEndpoint.parse(self.base_url)
        if endpoint.is_loopback and (resolved := self._resolve_dev_identity(endpoint)).local_development_credential:
            self.replace_identity(resolved)

    def retarget_loopback_endpoint(self, base_url: str) -> bool:
        """Point this session at another literal loopback plane when safe."""

        from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

        if self.client_factory is None or self.overrides.base_url is not None or self.identity.token is not None:
            return False
        target = ControlPlaneEndpoint.parse(base_url)
        current = ControlPlaneEndpoint.parse(self.base_url)
        if not (target.is_loopback and current.is_loopback):
            return False
        identity = self._resolve_dev_identity(target)
        self.client = self.client_factory(target.url, identity.headers())
        self.identity = identity
        self.base_url = target.url
        return True

    def _persist_context(
        self,
        key: str,
        *,
        fleet: str | None,
        org_id: str | None,
        project_id: str | None,
        base_url: str | None = None,
        autoscale_cache_dir: Path | None = None,
        inherit_session_scope: bool = False,
        update_base_url: bool = False,
        explicit_name: str | None = None,
    ) -> EyvanContext:
        existing = self.context_config.contexts.get(key)
        fallback_org = existing.org_id if existing is not None else (self.org_id if inherit_session_scope else None)
        fallback_proj = (
            existing.project_id if existing is not None else (self.project_id if inherit_session_scope else None)
        )
        context = EyvanContext(
            fleet=fleet,
            org_id=org_id or self.overrides.org_id or fallback_org or DEFAULT_ORG_ID,
            project_id=project_id or self.overrides.project_id or fallback_proj or DEFAULT_PROJECT_ID,
            base_url=base_url
            or self.overrides.base_url
            or (existing.base_url if existing is not None else self.base_url),
            autoscale_cache_dir=(
                str(autoscale_cache_dir)
                if autoscale_cache_dir is not None
                else (existing.autoscale_cache_dir if existing is not None else None)
            ),
        )
        self.context_config = self.context_store.activate(context, name=explicit_name)
        if update_base_url:
            self.base_url = context.base_url
        self.org_id = context.org_id
        self.project_id = context.project_id
        return context

    def activate_fleet(
        self,
        fleet: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        autoscale_cache_dir: Path | None = None,
    ) -> EyvanContext:
        return self._persist_context(
            fleet, fleet=fleet, org_id=org_id, project_id=project_id, autoscale_cache_dir=autoscale_cache_dir
        )

    def save_plane_context(
        self, base_url: str, *, org_id: str | None = None, project_id: str | None = None
    ) -> tuple[str, EyvanContext]:
        from eyvan.sdk.contexts import plane_context_name

        name = plane_context_name(base_url)
        ctx = self._persist_context(
            name,
            fleet=None,
            org_id=org_id,
            project_id=project_id,
            base_url=base_url,
            update_base_url=True,
            explicit_name=name,
        )
        return name, ctx

    def select_context(self, fleet: str, *, org_id: str | None = None, project_id: str | None = None) -> EyvanContext:
        return self._persist_context(
            fleet, fleet=fleet, org_id=org_id, project_id=project_id, inherit_session_scope=True, update_base_url=True
        )
