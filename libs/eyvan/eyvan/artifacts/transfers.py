# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scoped transfer URLs for control-plane-managed callable artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from eyvan.artifacts.managed import (
    ArtifactAction,
    ArtifactTokenSigner,
    ManagedArtifactKind,
    ManagedArtifactStore,
    parse_managed_uri,
)
from eyvan.artifacts.managed import result_uri as managed_result_uri

_TRANSFER_SPECS = {
    ManagedArtifactKind.CALLABLES: (ArtifactAction.READ, True, "callable download"),
    ManagedArtifactKind.WORKSPACES: (ArtifactAction.READ, True, "workspace download"),
    ManagedArtifactKind.RESULTS: (ArtifactAction.WRITE, False, "result upload"),
}


def progress_report_uri(workload_id: str, generation: int) -> str:
    """Return the generation-bound managed URI used to scope progress-report tokens."""
    return managed_result_uri(f"{workload_id}-g{generation}")


@dataclass(frozen=True, slots=True)
class ManagedArtifactTransfer:
    """A token-free transfer URL and its separately transported credential."""

    url: str
    token: str


_Tx = ManagedArtifactTransfer


@dataclass(frozen=True, slots=True)
class ManagedArtifactAccess:
    """Bind managed storage, transfer authorization, and the public API route."""

    store: ManagedArtifactStore
    signer: ArtifactTokenSigner
    public_url: str
    token_ttl_seconds: int

    def __post_init__(self) -> None:
        parsed = urlsplit(self.public_url.strip().rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("managed artifact public URL must be an absolute HTTP or HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("managed artifact public URL cannot contain credentials, a query, or a fragment")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("managed artifact public URL has an invalid port") from exc
        if self.token_ttl_seconds <= 0:
            raise ValueError("managed artifact token TTL must be positive")
        object.__setattr__(self, "public_url", urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", "")))

    def _transfer(
        self, kind: ManagedArtifactKind, uri: str, org_id: str, proj: str, wl: str, ttl_s: int | None = None
    ) -> _Tx:
        action, expires, label = _TRANSFER_SPECS[kind]
        ref = parse_managed_uri(uri)
        if ref.kind is not kind:
            raise ValueError(f"{label} requires an eyvan://{kind.value} URI")
        ttl = (self.token_ttl_seconds if ttl_s is None else ttl_s) if expires else None
        tok = self.signer.issue(
            action, ref.uri, org_id=org_id, project_id=proj, workload_id=wl, ttl_seconds=ttl, expires=expires
        )
        q = urlencode({"org_id": org_id, "project_id": proj, "workload_id": wl})
        return _Tx(f"{self.public_url}/api/v1/artifacts/{ref.kind.value}/{ref.object_id}/content?{q}", tok)

    def callable_download_transfer(
        self, uri: str, *, org_id: str, project_id: str, workload_id: str, ttl_seconds: int | None = None
    ) -> _Tx:
        """Issue a scoped callable download transfer for one workload."""
        return self._transfer(ManagedArtifactKind.CALLABLES, uri, org_id, project_id, workload_id, ttl_seconds)

    def workspace_download_transfer(
        self, uri: str, *, org_id: str, project_id: str, workload_id: str, ttl_seconds: int | None = None
    ) -> _Tx:
        """Issue a scoped workspace-bundle download transfer for one workload."""
        return self._transfer(ManagedArtifactKind.WORKSPACES, uri, org_id, project_id, workload_id, ttl_seconds)

    def result_upload_transfer(self, uri: str, *, org_id: str, project_id: str, workload_id: str) -> _Tx:
        """Issue a generation-revoked result upload transfer for one workload."""
        return self._transfer(ManagedArtifactKind.RESULTS, uri, org_id, project_id, workload_id)

    def progress_report_transfer(
        self, *, org_id: str, project_id: str, workload_id: str, generation: int, result_uri: str | None = None
    ) -> _Tx:
        """Issue a generation-revoked progress-report transfer for one workload attempt."""
        use_res = result_uri is not None and result_uri.startswith("eyvan://")
        scope = parse_managed_uri(result_uri).uri if use_res else progress_report_uri(workload_id, generation)  # type: ignore[arg-type]
        tok = self.signer.issue(
            ArtifactAction.WRITE, scope, org_id=org_id, project_id=project_id, workload_id=workload_id, expires=False
        )
        return _Tx(self.progress_report_url(workload_id=workload_id, org_id=org_id, project_id=project_id), tok)

    def progress_report_url(self, *, workload_id: str, org_id: str, project_id: str) -> str:
        """Return the progress-report URL for one running workload attempt."""
        q = urlencode({"org_id": org_id, "project_id": project_id})
        return f"{self.public_url}/api/v1/workloads/{quote(workload_id, safe='')}/progress-reports?{q}"


__all__ = ("ManagedArtifactAccess", "ManagedArtifactTransfer", "progress_report_uri")
