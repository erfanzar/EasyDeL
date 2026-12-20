# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Eyvan command composition root with lazy subcommand loading."""

from __future__ import annotations

import importlib
import sys
import typing as tp
from collections.abc import Iterator, Mapping, MutableMapping

import click
from click.core import ParameterSource

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.http import EyvanApiError, EyvanClient

_DEFAULT_BASE_URL = "http://127.0.0.1:8080"

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ControlPlaneEndpoint": ("eyvan.sdk.client.endpoint", "ControlPlaneEndpoint"),
    "resolve_control_plane_identity": ("eyvan.sdk.client.identity", "resolve_control_plane_identity"),
    "EyvanApiError": ("eyvan.sdk.commands.http", "EyvanApiError"),
    "EyvanClient": ("eyvan.sdk.commands.http", "EyvanClient"),
    "CliSession": ("eyvan.sdk.commands.state", "CliSession"),
    "ContextOverrides": ("eyvan.sdk.commands.state", "ContextOverrides"),
    "DEFAULT_BASE_URL": ("eyvan.sdk.contexts", "DEFAULT_BASE_URL"),
    "ContextConfigError": ("eyvan.sdk.contexts", "ContextConfigError"),
    "FileContextStore": ("eyvan.sdk.contexts", "FileContextStore"),
    "discover_node_context": ("eyvan.sdk.node", "discover_node_context"),
    "discover_node_token_or_warn": ("eyvan.sdk.node", "discover_node_token_or_warn"),
    "team_token_or_warn": ("eyvan.sdk.team_credentials", "team_token_or_warn"),
    "stream_is_terminal": ("eyvan.sdk.terminal", "stream_is_terminal"),
    "terminal_console": ("eyvan.sdk.terminal", "terminal_console"),
    "LocalDevelopmentCredentialError": ("eyvan.server.local.auth", "LocalDevelopmentCredentialError"),
}

# Top-level command -> (eyvan.sdk.commands.<module>, static short help for fast `eyvan --help`).
_COMMANDS: dict[str, tuple[str, str]] = {
    "artifacts": ("artifacts", "Inspect and hold managed artifacts."),
    "ask": ("assistant", "Ask the fleet assistant (sizing, which fleet, quota, why a job waits)."),
    "assistant": ("assistant", "The fleet assistant's LLM providers."),
    "autoscale": ("autoscale", "Generate, cache, and select Spot TPU autoscale fleet configurations."),
    "budget": ("governance", "Read and set monetary admission budgets."),
    "capacity": ("capacity", "Inspect available capacity, pools, cells, and leases."),
    "cell-delete": ("operations", "Release a drained cell after all leases have ended."),
    "cell-drain": ("operations", "Drain a cell without terminating its running workloads."),
    "cells": ("operations", "List the machines this fleet currently holds."),
    "config": ("fleets", "Inspect declarative fleet configuration."),
    "connect": ("connect", "Point this machine at a control plane somebody else runs."),
    "context": ("contexts", "Show the active persistent context."),
    "dashboard": ("dashboard", "Open the dashboard hosted by the configured control plane."),
    "dashboard-dev": ("dashboard", "Run the source-checkout-only Vite dashboard against this session."),
    "demo": ("demo", "Run a disposable CPU callable through a private loopback fleet; no cloud access."),
    "doctor": ("doctor", "Check credentials, connectivity, and fleet readiness before submitting."),
    "down": ("fleets", "Drain and release every cell managed by FLEET_OR_CONFIG (fleet name or config YAML)."),
    "evaluations": ("evaluations", "Discover benchmarks, preview, start and inspect evaluations."),
    "events": ("operations", "List ordered audit events for a project."),
    "experiments": ("track", "Manage collaborative experiments, speedruns, and leaderboards."),
    "federation": ("federation", "Administer peer control planes and the budget slices issued to them."),
    "gcp": ("gcp", "Browse and connect operator-owned hardware (never create or delete TPUs)."),
    "get": ("resources", "Get the one record of KIND named RESOURCE_ID."),
    "grant": ("tenancy", "Issue and revoke durable role grants."),
    "head": ("head", "Stand up and operate one Eyvan control-plane head on GCP."),
    "inference": ("inference", "Deploy and operate Spot-resilient, load-balanced multi-replica inference fleets."),
    "leases": ("operations", "List capacity leases for a project."),
    "list": ("resources", "List every record of KIND, or print the vocabulary when KIND is omitted."),
    "login": ("team", "Sign in to a team Eyvan plane and remember a personal token for it."),
    "logout": ("team", "Revoke this machine's token for a plane (default: the current one) and forget it."),
    "mcp": ("mcp", "Use this plane as an MCP tool server (Xerxes, Claude Code, Codex, Cursor)."),
    "org": ("tenancy", "Register and inspect organizations."),
    "policy": ("governance", "Read and set project scheduling policy."),
    "preemption-force-finalize": ("operations", "Attest stopped victims are terminal and retry plan settlement."),
    "process": ("query", "Ask the control-plane process what it is doing right now."),
    "project": ("tenancy", "Register and inspect projects inside an organization."),
    "proof": ("proof", "Decide a hardware proof's stated criterion against the live plane."),
    "query": ("query", "Run one read-only STATEMENT against the control plane's database."),
    "quota": ("governance", "Read and set hierarchical resource quotas."),
    "race": ("race", "Request capacity in many zones at once to learn (or grab) what a project can really get."),
    "requests": ("assistant", "Capacity and approval requests to the fleet admins (team mode)."),
    "research": (
        "research",
        "Budgeted research plans: approve jobs and a budget once; the plane runs and iterates them as you.",
    ),
    "run": ("workloads", "Queue COMMAND on hardware you name, or on TYPE / FLEET/TYPE."),
    "runs": ("track", "List and inspect tracked runs through the configured control plane."),
    "runtime": ("runtime", "Prepare the local native GCP runtime used by Eyvan fleets."),
    "service": ("services", "Inspect a managed service: replica health and decision history."),
    "size": ("assistant", "Estimate TPU memory for a job and the smallest slice that fits (EasyDeL-style)."),
    "soak": ("soak", "Observe the host-side P8 boundary and emit pass/fail/inconclusive JSON."),
    "soak-monitor": ("soak_monitor", "Measure the control plane from outside it and post proof-bound P8 evidence."),
    "start": ("start", "Find the control planes that already exist, and connect to one."),
    "status": ("fleets", "Show server-side pool and cell status for a fleet."),
    "storage": ("storage", "Configure and query Eyvan regional GCS storage and the default monitoring bucket."),
    "system-reconcile": ("governance", "Run one scheduling reconcile pass on the leader."),
    "team": ("team_up", "Manage a team-mode Eyvan plane and inspect the project calendar."),
    "tokens": ("team", "Your personal API tokens (team mode)."),
    "track": ("track", "Start or inspect the run tracker and replay locally spilled metrics."),
    "up": ("fleets", "Create a declared fleet, or select a generated autoscale fleet when omitted."),
    "use": ("contexts", "Save FLEET and its account scope as the active context."),
    "users": ("team", "Team accounts on this plane (team mode)."),
    "webhook": ("governance", "Push this project's lifecycle events instead of polling."),
    "workload": ("workloads", "Submit and operate whole workloads."),
    "workload-force-finalize": ("operations", "Settle a workload whose stop the worker will never confirm."),
}

__all__ = ("EyvanApiError", "EyvanClient", "main")


def _truncate_help(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    words: list[str] = []
    total = 0
    for word in text.split():
        added = len(word) + (1 if words else 0)
        if total + added > limit - 3:
            break
        words.append(word)
        total += added
    return f"{' '.join(words)}..." if words else f"{text[: limit - 3]}..."


def _attr(name: str) -> tp.Any:
    """Resolve module-level dependencies lazily while honouring test monkeypatches."""

    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_ATTRS})


class _LazyCommandMap(MutableMapping[str, click.Command]):
    """MutableMapping backing ``_EyvanGroup.commands`` that imports subcommand modules on demand."""

    def __init__(self, group: click.Group, specs: Mapping[str, tuple[str, str]]) -> None:
        self._group = group
        self._specs = dict(specs)
        self._loaded: dict[str, click.Command] = {}
        self._loaded_modules: set[str] = set()

    def _load_for(self, name: str) -> None:
        spec = self._specs.get(name)
        if spec is None or spec[0] in self._loaded_modules:
            return
        self._loaded_modules.add(spec[0])
        module = importlib.import_module(f"eyvan.sdk.commands.{spec[0]}")
        for attr_name, value in vars(module).items():
            if attr_name.startswith("register_") and attr_name.endswith("_commands") and callable(value):
                value(self._group)
                return

    def __getitem__(self, key: str) -> click.Command:
        if key not in self._loaded and key in self._specs:
            self._load_for(key)
        return self._loaded[key]

    def __setitem__(self, key: str, value: click.Command) -> None:
        self._loaded[key] = value

    def __delitem__(self, key: str) -> None:
        removed = self._loaded.pop(key, None) is not None
        removed = (self._specs.pop(key, None) is not None) or removed
        if not removed:
            raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._loaded or key in self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(dict.fromkeys((*self._specs, *self._loaded)))

    def __len__(self) -> int:
        return len(self._specs.keys() | self._loaded.keys())

    def short_help(self, name: str, limit: int) -> str:
        if (cmd := self._loaded.get(name)) is not None:
            return cmd.get_short_help_str(limit=limit)
        spec = self._specs.get(name)
        return _truncate_help(spec[1], limit) if spec is not None else ""

    def is_hidden(self, name: str) -> bool:
        cmd = self._loaded.get(name)
        return bool(cmd.hidden) if cmd is not None else False


class _EyvanGroup(click.Group):
    """Root CLI group with lazy command loading and pre-session ``--help`` detection."""

    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        super().__init__(*args, **kwargs)
        self.commands = _LazyCommandMap(self, _COMMANDS)  # type: ignore[assignment]

    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted(self.commands)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return self.commands.get(cmd_name)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        lazy_map = self.commands
        if not isinstance(lazy_map, _LazyCommandMap):
            return super().format_commands(ctx, formatter)
        names = [name for name in self.list_commands(ctx) if not lazy_map.is_hidden(name)]
        if not names:
            return
        limit = formatter.width - 6 - max(len(name) for name in names)
        with formatter.section("Commands"):
            formatter.write_dl([(name, lazy_map.short_help(name, limit)) for name in names])

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        help_names = set(ctx.help_option_names)
        ctx.meta["eyvan_help_requested"] = any(
            token in help_names for token in (args[: args.index("--")] if "--" in args else args)
        )
        return super().parse_args(ctx, args)


@click.group(cls=_EyvanGroup)
@click.option("--url", envvar="EYVAN_URL", show_default=_DEFAULT_BASE_URL)
@click.option("--token", envvar="EYVAN_TOKEN")
@click.option("--user", envvar="EYVAN_DEV_USER")
@click.option("--org", envvar="EYVAN_ORG")
@click.option("--project", envvar="EYVAN_PROJECT")
@click.option("--role", envvar="EYVAN_ROLE", default="operator", show_default=True)
@click.pass_context
def main(
    ctx: click.Context,
    url: str | None,
    token: str | None,
    user: str | None,
    org: str | None,
    project: str | None,
    role: str,
) -> None:
    """Operate workloads and fleet governance through Eyvan."""

    if (
        ctx.resilient_parsing
        or ctx.meta.get("eyvan_help_requested")
        or ctx.invoked_subcommand in {"demo", "race", "storage"}
    ):
        return
    try:
        import readline  # noqa: F401
    except ImportError:
        pass
    context_store = _attr("FileContextStore")()
    try:
        context_config = context_store.load()
    except _attr("ContextConfigError") as exc:
        raise click.ClickException(str(exc)) from exc
    active_context = context_config.active or _attr("discover_node_context")()
    overrides = _attr("ContextOverrides")(base_url=url, org_id=org, project_id=project)
    base_url = url or (active_context.base_url if active_context else _DEFAULT_BASE_URL)
    if ctx.invoked_subcommand == "mcp":
        from eyvan.sdk.commands.mcp import mcp_endpoint

        endpoint = mcp_endpoint(base_url)
    else:
        endpoint = _attr("ControlPlaneEndpoint").parse(base_url)
    org_id = org or (active_context.org_id if active_context else None)
    project_id = project or (active_context.project_id if active_context else None)

    warn = lambda message: click.echo(message, err=True)  # noqa: E731
    resolved_token = (
        token
        or _attr("team_token_or_warn")(endpoint.url, warn=warn)
        or _attr("discover_node_token_or_warn")(endpoint, warn=warn)
    )
    if (
        token is None
        and resolved_token is None
        and user is None
        and endpoint.is_loopback
        and ctx.get_parameter_source("role") is ParameterSource.DEFAULT
    ):
        role = "fleet_admin"
        if _attr("stream_is_terminal")(sys.stderr) and ctx.invoked_subcommand not in {"login", "logout"}:
            _attr("terminal_console")(sys.stderr).print(
                f"[dim]development plane[/dim] {endpoint.url} "
                "[dim]· acting as[/dim] fleet_admin [dim](--role to change)[/dim]"
            )
    try:
        identity = _attr("resolve_control_plane_identity")(
            endpoint, token=resolved_token, dev_user=user, dev_org=org_id, dev_project=project_id, dev_roles=role
        )
    except _attr("LocalDevelopmentCredentialError") as exc:
        raise click.ClickException(str(exc)) from exc
    ctx.obj = _attr("CliSession")(
        client=_attr("EyvanClient")(endpoint.url, headers=identity.headers()),
        identity=identity,
        context_store=context_store,
        context_config=context_config,
        base_url=endpoint.url,
        org_id=org_id,
        project_id=project_id,
        overrides=overrides,
        client_factory=_client_for,
    )


def _client_for(url: str, headers: Mapping[str, str]) -> EyvanClient:
    """Build a CLI client, resolving ``EyvanClient`` at call time for embedding and tests."""

    return _attr("EyvanClient")(url, headers=headers)


if __name__ == "__main__":
    main()
