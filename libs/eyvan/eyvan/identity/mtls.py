# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Mutual TLS contexts and outward-in rollout validation across control plane, agent, and worker."""

from __future__ import annotations

import ssl
import typing as tp
from dataclasses import dataclass, replace

from eyvan._internal.compat import StrEnum


class MutualTlsMode(StrEnum):
    OFF = "off"
    PERMISSIVE = "permissive"
    REQUIRED = "required"


class TlsSurface(StrEnum):
    CONTROL_PLANE = "control_plane"
    AGENT = "agent"
    WORKER = "worker"


MUTUAL_TLS_EDGES: tp.Final[tuple[tuple[TlsSurface, TlsSurface], ...]] = (
    (TlsSurface.CONTROL_PLANE, TlsSurface.AGENT),
    (TlsSurface.AGENT, TlsSurface.WORKER),
)


class MutualTlsError(RuntimeError):
    """Base error for mutual-TLS configuration and rollout refusals."""


class MutualTlsRolloutError(MutualTlsError):
    """A rollout step would strand a client that is still running."""


class MutualTlsConfigurationError(MutualTlsError, ValueError):
    """Mutual TLS is enabled but its files or mode do not form a usable context."""


@dataclass(frozen=True, slots=True)
class MutualTlsFiles:
    trust_bundle: str = ""
    certificate: str = ""
    private_key: str = ""

    @property
    def has_trust_anchor(self) -> bool:
        return bool(self.trust_bundle)

    @property
    def has_identity(self) -> bool:
        return bool(self.certificate and self.private_key)


@dataclass(frozen=True, slots=True)
class SurfaceMutualTls:
    server_mode: MutualTlsMode = MutualTlsMode.OFF
    client_certificate: bool = False
    trust_anchor: bool = False


@dataclass(frozen=True, slots=True)
class FleetMutualTls:
    control_plane: SurfaceMutualTls = SurfaceMutualTls()
    agent: SurfaceMutualTls = SurfaceMutualTls()
    worker: SurfaceMutualTls = SurfaceMutualTls()

    def surface(self, surface: TlsSurface) -> SurfaceMutualTls:
        return tp.cast(SurfaceMutualTls, getattr(self, surface.value))

    def with_surface(self, surface: TlsSurface, position: SurfaceMutualTls) -> FleetMutualTls:
        return replace(self, **{surface.value: position})

    @property
    def enabled_anywhere(self) -> bool:
        return any(
            self.surface(n).server_mode is not MutualTlsMode.OFF or self.surface(n).client_certificate
            for n in TlsSurface
        )


def validate_fleet_state(state: FleetMutualTls) -> None:
    """Refuse a fleet position where a surface lacks its trust anchor or strands a client."""
    for name in TlsSurface:
        pos = state.surface(name)
        if not pos.trust_anchor and (pos.server_mode is not MutualTlsMode.OFF or pos.client_certificate):
            action = "verify peer certificates" if pos.server_mode is not MutualTlsMode.OFF else "present a certificate"
            raise MutualTlsRolloutError(f"{name} cannot {action} before it holds the trust anchor")
    for client, server in MUTUAL_TLS_EDGES:
        if state.surface(server).server_mode is MutualTlsMode.REQUIRED and not state.surface(client).client_certificate:
            raise MutualTlsRolloutError(
                f"{server} would require a certificate that {client} does not present, stranding it"
            )


def validate_rollout_step(before: FleetMutualTls, after: FleetMutualTls) -> None:
    """Refuse any transition that strands a client or has no safe restart order."""
    validate_fleet_state(after)
    for client, server in MUTUAL_TLS_EDGES:
        req = (
            before.surface(server).server_mode is not MutualTlsMode.REQUIRED
            and after.surface(server).server_mode is MutualTlsMode.REQUIRED
        )
        if req and not before.surface(client).client_certificate and after.surface(client).client_certificate:
            raise MutualTlsRolloutError(
                f"{server} must not begin requiring certificates in the same step that {client} begins presenting one; "
                "roll the client out first and confirm it before requiring"
            )


def enablement_plan() -> tuple[FleetMutualTls, ...]:
    """Return the safe rollout sequence from fully off to required everywhere."""
    m, s = MutualTlsMode, TlsSurface
    anchored = SurfaceMutualTls(trust_anchor=True)
    cur = FleetMutualTls(anchored, anchored, anchored)
    steps = [FleetMutualTls(), cur]
    for surf, field_name, val in (
        (s.WORKER, "server_mode", m.PERMISSIVE),
        (s.AGENT, "server_mode", m.PERMISSIVE),
        (s.AGENT, "client_certificate", True),
        (s.CONTROL_PLANE, "client_certificate", True),
        (s.WORKER, "server_mode", m.REQUIRED),
        (s.AGENT, "server_mode", m.REQUIRED),
    ):
        cur = cur.with_surface(surf, replace(cur.surface(surf), **{field_name: val}))
        steps.append(cur)
    return tuple(steps)


def parse_mutual_tls_mode(value: str | None) -> MutualTlsMode:
    if value is None or not value.strip():
        return MutualTlsMode.OFF
    try:
        return MutualTlsMode(value.strip().lower())
    except ValueError:
        choices = ", ".join(m.value for m in MutualTlsMode)
        raise MutualTlsConfigurationError(f"mutual TLS mode must be one of: {choices}") from None


def _require_server_verify_mode(mode: MutualTlsMode, files: MutualTlsFiles) -> ssl.VerifyMode:
    if not files.has_identity:
        raise MutualTlsConfigurationError("a mutual TLS server requires a certificate and private key")
    if not files.has_trust_anchor:
        raise MutualTlsConfigurationError("a mutual TLS server requires a trust bundle to verify its clients")
    return ssl.CERT_REQUIRED if mode is MutualTlsMode.REQUIRED else ssl.CERT_OPTIONAL


def _build_ssl_context(
    purpose: ssl.Purpose, files: MutualTlsFiles, *, verify_mode: ssl.VerifyMode | None = None, load_identity: bool
) -> ssl.SSLContext:
    ctx = ssl.create_default_context(purpose=purpose, cafile=files.trust_bundle)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if verify_mode is not None:
        ctx.verify_mode = verify_mode
    if load_identity:
        try:
            ctx.load_cert_chain(certfile=files.certificate, keyfile=files.private_key)
        except (OSError, ssl.SSLError):
            raise MutualTlsConfigurationError(
                f"mutual TLS certificate {files.certificate!r} and key could not be loaded"
            ) from None
    return ctx


def client_ssl_context(files: MutualTlsFiles) -> ssl.SSLContext | None:
    if not files.has_trust_anchor and not files.has_identity:
        return None
    if not files.has_trust_anchor:
        raise MutualTlsConfigurationError("a mutual TLS client requires a trust bundle to verify its server")
    return _build_ssl_context(ssl.Purpose.SERVER_AUTH, files, load_identity=files.has_identity)


def server_ssl_context(mode: MutualTlsMode, files: MutualTlsFiles) -> ssl.SSLContext | None:
    if mode is MutualTlsMode.OFF:
        return None
    return _build_ssl_context(
        ssl.Purpose.CLIENT_AUTH, files, verify_mode=_require_server_verify_mode(mode, files), load_identity=True
    )


def server_ssl_options(mode: MutualTlsMode, files: MutualTlsFiles) -> dict[str, object]:
    if mode is MutualTlsMode.OFF:
        return {}
    verify_mode = _require_server_verify_mode(mode, files)

    def context_factory(_cfg: object, _default: object) -> ssl.SSLContext:
        ctx = server_ssl_context(mode, files)
        assert ctx is not None
        return ctx

    opts = {"ssl_certfile": files.certificate, "ssl_keyfile": files.private_key, "ssl_ca_certs": files.trust_bundle}
    return {
        **opts,
        "ssl_cert_reqs": int(verify_mode),
        "ssl_version": int(ssl.PROTOCOL_TLS_SERVER),
        "ssl_context_factory": context_factory,
    }
