# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Managed-service inspection commands for the Eyvan CLI."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

MAX_DECISION_HISTORY = 500


@dataclass(frozen=True, slots=True)
class ServiceCommandService:
    """Typed application service used by managed-service Click callbacks."""

    session: CliSession
    renderer: common.JsonRenderer = field(default_factory=common.JsonRenderer)

    def health(self, service_id: str) -> None:
        """Emit one service's replica health exactly as the server reports it."""

        self.renderer.emit(self.session.client.request("GET", f"/api/v1/workloads/{service_id}/service-health"))

    def decisions(self, service_id: str, *, limit: int) -> None:
        """Emit one service's newest committed decisions, unchanged."""

        self.renderer.emit(
            self.session.client.request(
                "GET", f"/api/v1/workloads/{service_id}/service-decisions", params={"limit": limit}
            )
        )


@click.group("service")
def service() -> None:
    """Inspect a managed service: replica health and decision history."""


@service.command("health")
@click.argument("service_id")
@click.pass_obj
def service_health(session: CliSession, service_id: str) -> None:
    """Report every replica's health, keeping UNKNOWN distinct from unhealthy."""
    ServiceCommandService(session).health(service_id)


@service.command("decisions")
@click.argument("service_id")
@click.option("--limit", type=click.IntRange(1, MAX_DECISION_HISTORY), default=50, show_default=True, help="Max rows.")
@click.pass_obj
def service_decisions(session: CliSession, service_id: str, limit: int) -> None:
    """List what was observed, what was decided and why, newest first."""
    ServiceCommandService(session).decisions(service_id, limit=limit)


def register_service_commands(group: click.Group) -> None:
    """Attach managed-service commands to the root command group."""
    group.add_command(service)


__all__ = (
    "MAX_DECISION_HISTORY",
    "ServiceCommandService",
    "register_service_commands",
    "service",
    "service_decisions",
    "service_health",
)
