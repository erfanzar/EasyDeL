# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared deterministic helpers and declarative Click primitives for Eyvan CLI commands."""

from __future__ import annotations

import json
import shlex
import typing as tp
import warnings
from pathlib import Path

import click

if tp.TYPE_CHECKING:
    from eyvan._internal.json_types import JsonObject, JsonValue
    from eyvan.capacity.fleet_config import EyvanFleetConfig
    from eyvan.sdk.commands.state import CliSession
    from eyvan.sdk.tables import Column

F = tp.TypeVar("F", bound=tp.Callable[..., tp.Any])
T = tp.TypeVar("T")


class JsonRenderer:
    """Stable JSON output used by machine-readable CLI paths."""

    def emit(self, value: JsonValue) -> None:
        """Write one deterministic JSON document to stdout."""

        click.echo(json.dumps(value, indent=2, sort_keys=True))


JSON_RENDERER = JsonRenderer()


def emit_json(value: JsonValue) -> None:
    """Emit one deterministic JSON document to stdout."""

    JSON_RENDERER.emit(value)


def emit_lines(lines: tp.Iterable[str]) -> None:
    """Write pre-rendered lines to stdout."""

    for line in lines:
        click.echo(line)


def emit_result(
    renderer: JsonRenderer,
    response: JsonValue,
    headline: str,
    *,
    as_json: bool,
    fields: tuple[str, ...] | None = None,
) -> None:
    """Report what a mutation did, or its record when asked for the record."""

    if as_json:
        renderer.emit(response)
        return
    from eyvan.sdk.tables import describe

    emit_lines(describe(headline, response, fields=fields))


def emit_table(
    rows: tp.Sequence[tp.Any],
    columns: tp.Sequence[Column],
    *,
    as_json: bool,
    raw: JsonValue | None = None,
    empty: str = "None.",
) -> None:
    """Emit either JSON or a rendered terminal table."""

    if as_json:
        emit_json(rows if raw is None else raw)
        return
    from eyvan.sdk.tables import render

    emit_lines(render(rows, columns, empty=empty))


def compact_params(**kwargs: tp.Any) -> dict[str, tp.Any]:
    """Return a dict containing only non-None entries."""

    return {key: value for key, value in kwargs.items() if value is not None}


def scoped_params(
    session: CliSession,
    *,
    org_id: str | None = None,
    project_id: str | None = None,
    **extra: tp.Any,
) -> dict[str, tp.Any]:
    """Resolve ``org_id`` / ``project_id`` from ``session`` and merge non-None extras."""

    scope = session.workload_scope(org_id=org_id, project_id=project_id)
    return {"org_id": scope.org_id, "project_id": scope.project_id, **compact_params(**extra)}


def idempotency_headers(operation: str, key: str | None, *, prefix: str = "cli") -> dict[str, str]:
    """Build an ``Idempotency-Key`` header via the shared key factory."""

    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory

    return {"Idempotency-Key": IdempotencyKeyFactory(prefix=prefix).create(operation, key)}


def optional_idempotency_headers(key: str | None) -> dict[str, str]:
    """Return an ``Idempotency-Key`` header only when the caller passed one."""

    return {} if key is None else {"Idempotency-Key": key}


def validated_model(model_cls: type[T], **kwargs: tp.Any) -> T:
    """Instantiate a Pydantic/value model, converting validation errors to ClickException."""

    from pydantic import ValidationError

    try:
        return model_cls(**kwargs)
    except (ValidationError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def api_request(
    session: CliSession,
    method: str,
    path: str,
    *,
    params: tp.Mapping[str, tp.Any] | None = None,
    json_body: JsonObject | None = None,
    headers: tp.Mapping[str, str] | None = None,
    operation: str | None = None,
    idempotency_key: str | None = None,
) -> JsonValue:
    """Execute one control-plane API call with optional automatic idempotency header."""

    merged_headers = dict(headers or {})
    if operation is not None:
        merged_headers.update(idempotency_headers(operation, idempotency_key))
    elif idempotency_key is not None:
        merged_headers["Idempotency-Key"] = idempotency_key
    return session.client.request(
        method,
        path,
        params=params,
        json=json_body,
        headers=merged_headers or None,
    )


def scope_options(
    *,
    org: bool = True,
    project: bool = True,
    required: bool = False,
    org_help: str | None = None,
    project_help: str | None = None,
) -> tp.Callable[[F], F]:
    """Attach standard ``--org`` and/or ``--project`` Click options."""

    def decorator(func: F) -> F:
        if project:
            func = click.option("--project", "project_id", required=required, help=project_help)(func)
        if org:
            func = click.option("--org", "org_id", required=required, help=org_help)(func)
        return func

    return decorator


def json_option(help_text: str | None = None, *, param: str = "as_json") -> tp.Callable[[F], F]:
    """Attach a standard ``--json`` flag."""

    return click.option("--json", param, is_flag=True, help=help_text)


def idempotency_option(help_text: str | None = None) -> tp.Callable[[F], F]:
    """Attach a standard ``--idempotency-key`` option."""

    return click.option("--idempotency-key", help=help_text)


def register_all(group: click.Group, *commands: click.Command) -> None:
    """Attach every command in ``commands`` to ``group``."""

    for command in commands:
        group.add_command(command)


def add_get_command(
    group: click.Group,
    name: str,
    path_template: str,
    *,
    help_text: str,
    arg_name: str | None = None,
    scoped: bool = False,
    org_only: bool = False,
    json_flag: bool = False,
    columns: tp.Sequence[Column] | None = None,
    empty: str = "None.",
) -> click.Command:
    """Declaratively build and register a simple GET CLI subcommand."""

    def callback(session: CliSession, **kwargs: tp.Any) -> None:
        org_id = kwargs.pop("org_id", None)
        project_id = kwargs.pop("project_id", None)
        as_json = bool(kwargs.pop("as_json", True))
        params: dict[str, tp.Any] | None = None
        path_vars = dict(kwargs)
        if scoped:
            params = scoped_params(session, org_id=org_id, project_id=project_id)
            path_vars.setdefault("org_id", params["org_id"])
            path_vars.setdefault("project_id", params["project_id"])
        elif org_only:
            scope = session.workload_scope(org_id=org_id)
            path_vars["org_id"] = scope.org_id
            if "{org_id}" not in path_template:
                params = {"org_id": scope.org_id}
        payload = session.client.request("GET", path_template.format(**path_vars), params=params)
        if columns is not None and not as_json and isinstance(payload, list):
            emit_table(payload, columns, as_json=False, empty=empty)
            return
        emit_json(payload)

    wrapped: tp.Any = click.pass_obj(callback)
    if json_flag:
        wrapped = json_option()(wrapped)
    if scoped:
        wrapped = scope_options()(wrapped)
    elif org_only:
        wrapped = scope_options(org=True, project=False)(wrapped)
    if arg_name is not None:
        wrapped = click.argument(arg_name)(wrapped)
    wrapped.__doc__ = help_text
    return group.command(name, help=help_text)(wrapped)


class FleetConfigLoader:
    """Load and validate public fleet YAML documents."""

    def load(self, path: Path) -> EyvanFleetConfig:
        """Return a validated config or a Click-facing actionable error."""

        import yaml
        from pydantic import ValidationError

        from eyvan.capacity.fleet_config import EyvanFleetConfig

        try:
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                config = EyvanFleetConfig.from_yaml(path)
        except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
            raise click.ClickException(f"invalid fleet configuration {path}: {exc}") from exc
        for message in dict.fromkeys(str(warning.message) for warning in raised):
            click.echo(f"{path}: {message}", err=True)
        return config


def parse_key_values(
    pairs: tp.Sequence[str],
    *,
    option: str = "--label",
    allow_empty_value: bool = True,
) -> dict[str, str]:
    """Parse repeated ``KEY=VALUE`` options into a mapping."""

    result: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if allow_empty_value:
            if not separator or not key.strip():
                raise click.ClickException(f"label {pair!r} must be KEY=VALUE")
            result[key.strip()] = value.strip()
        else:
            if not separator or not key or key != key.strip() or not value or value != value.strip():
                raise click.ClickException(f"{option} values must use KEY=VALUE with non-empty trimmed strings")
            result[key] = value
    return result


def parse_environment(values: tuple[str, ...], *, option: str = "--env") -> dict[str, str]:
    """Parse repeated ``KEY=VALUE`` options without accepting ambiguous input."""

    return parse_key_values(values, option=option, allow_empty_value=False)


def shell_command(values: tuple[str, ...]) -> str:
    """Return one safely quoted remote shell command."""

    return shlex.join(values)
