# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation commands over the authenticated, stateless Eyvan MCP endpoint."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import click

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.records import WorkloadState
from eyvan.sdk.commands import common, mcp

if TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_MAX_BYTES = 1_048_576
_RECOVER = (
    "Outcome unknown. Check state; retry only the identical spec in the same scope with the same --idempotency-key."
)
_INVALID = "Invalid evaluation response; check the plane version."
_SPEC_HELP = "JSON evaluation spec (not a tools/call envelope). Use - for stdin."


def _unique(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _read(path: str) -> JsonObject:
    # Don't let Click's file converter or a parser print the filename or input.
    try:
        with click.open_file(path, "rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) <= _MAX_BYTES:
            doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            if is_json_object(doc):
                return doc
    except (OSError, ValueError, RecursionError):
        pass
    raise click.UsageError("Supply a readable UTF-8 JSON object (up to 1 MiB, unique keys, finite numbers).")


def _identifier(value: object) -> bool:
    return (
        isinstance(value, str)
        and not value.startswith(("eyv_", "sk-"))
        and bool(re.fullmatch(r"[\w.@+-]{1,200}", value, re.ASCII))
    )


def _spec(session: CliSession, path: str, *, start: bool) -> JsonObject:
    spec = _read(path)
    if (
        spec.get("org_id", session.org_id) != session.org_id
        or spec.get("project_id", session.project_id) != session.project_id
    ):
        raise click.UsageError("Spec scope must match --org and --project.")
    source, live = spec.get("inference_workflow_id"), spec.get("live_endpoint")
    if (
        (source is None) == (live is None)
        or (source is not None and not _identifier(source))
        or (live is not None and not isinstance(live, dict))
    ):
        raise click.UsageError("Choose exactly one inference_workflow_id or live_endpoint object.")
    version = spec.get("inference_version")
    if "inference_version" in spec or (start and source is not None):
        if source is None or type(version) is not int or version < 1:
            raise click.UsageError("For a saved source, pin the positive integer inference_version from preview.")
    return spec


def _call(session: CliSession, name: str, args: JsonObject, *, key: str | None = None) -> JsonObject:
    if not all(s and s.strip() == s and len(s) <= 128 for s in (session.org_id, session.project_id)):
        raise click.UsageError("Set both --org and --project before evaluations or select a scoped context.")
    if not session.identity.headers():
        raise click.ClickException("Sign in with `eyvan login` before using evaluations.")
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-06-18",
        **mcp._scope_headers(session),
    }
    if key is not None:
        headers["Idempotency-Key"] = key
        args.update(confirm=True, idempotency_key=key)
    args.update(org_id=session.org_id, project_id=session.project_id)
    body: JsonObject = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
    try:
        reply = mcp._request(session, name, "POST", "/api/v1/mcp", body=body, headers=headers)
    except click.ClickException as exc:
        if key is not None:
            raise click.ClickException(f"{exc.message} {_RECOVER}") from None
        raise
    invalid = click.ClickException(_RECOVER if key is not None else _INVALID)
    if (
        not isinstance(reply, dict)
        or reply.get("jsonrpc") != "2.0"
        or type(reply.get("id")) is not int
        or reply["id"] != 1
        or "error" in reply
        or not isinstance(result := reply.get("result"), dict)
        or not isinstance(doc := result.get("structuredContent"), dict)
    ):
        raise invalid
    if result.get("isError") is True:
        status = doc.get("status")
        if type(status) is not int or not 400 <= status < 500:
            raise invalid
        hint = {
            403: "check project access and policy",
            404: "check the exact ID and scope",
            409: "check the pinned version and original request; preview changes again",
        }.get(status, "check the inputs and scope")
        raise click.ClickException(f"{name} rejected ({status}); {hint}.")
    if result.get("isError") is not False or "error" in doc:
        raise invalid
    return doc


def _fields(doc: JsonValue, names: str) -> JsonObject:
    # Only explicitly selected scalar fields. Neither free text nor arbitrary
    # subtrees (including tracker strings and next_action) are terminal-safe.
    if not isinstance(doc, dict):
        return {}
    return {
        k: v
        for k in names.split()
        if k in doc and ((v := doc[k]) is None or isinstance(v, (bool, int, float)) or _identifier(v))
    }


def _ids(value: JsonValue) -> list[JsonValue]:
    return [v for v in value if _identifier(v)] if isinstance(value, list) else []


def _emit(doc: JsonObject, as_json: bool) -> None:
    if as_json:
        return common.emit_json(doc)
    for key, value in doc.items():
        text = value if isinstance(value, str) else json.dumps(value)
        click.echo(f"{key}: {text if value is not None else 'unknown'}")


@click.group("evaluations")
def evaluations() -> None:
    """Discover benchmarks, preview, start and inspect evaluations."""


@evaluations.command("benchmarks")
@click.option("--search")
@click.option("--backend")
@click.option("--limit", type=click.IntRange(1, 50), default=10, show_default=True)
@click.option("--cursor", help="Continue a page with the same filters.")
@common.json_option("Emit the catalog page as JSON.")
@click.pass_obj
def benchmarks(
    session: CliSession, search: str | None, backend: str | None, limit: int, cursor: str | None, as_json: bool
) -> None:
    """List canonical benchmark IDs and execution prerequisites."""
    args: JsonObject = {"search": search, "backend": backend, "limit": limit, "cursor": cursor}
    page = _call(session, "list_benchmarks", {k: v for k, v in args.items() if v is not None})
    rows = page.get("benchmarks")
    if not isinstance(rows, list) or not all(isinstance(row, dict) and _identifier(row.get("id")) for row in rows):
        raise click.ClickException(_INVALID)
    view = _fields(page, "total next_cursor")
    view["benchmarks"] = [
        _fields(
            row,
            "id backend category primary_metric requires_code_execution requires_docker num_items default_k "
            "task_version metric_direction data_access prerequisites dependencies supported_modes",
        )
        for row in rows
    ]
    _emit(view, as_json)


@evaluations.command("preview")
@click.option("--file", "path", required=True, help=_SPEC_HELP)
@click.option("--precision-file", help="Optional inference precision profile JSON file.")
@common.json_option("Emit the preflight summary as JSON.")
@click.pass_obj
def preview(session: CliSession, path: str, precision_file: str | None, as_json: bool) -> None:
    """Review a target, eligibility and estimated USD cost without submitting."""
    spec = _spec(session, path, start=False)
    args: JsonObject = {"spec": spec}
    if precision_file is not None:
        args["precision"] = _read(precision_file)
    doc = _call(session, "preview_evaluation", args)
    version = doc.get("inference_version")
    if (
        doc.get("submitted") is not False
        or doc.get("inference_workflow_id") != spec.get("inference_workflow_id")
        or (spec.get("inference_workflow_id") and (type(version) is not int or version < 1))
        or ("inference_version" in spec and version != spec["inference_version"])
    ):
        raise click.ClickException(_INVALID)
    view = _fields(
        doc,
        "submitted target inference_workflow_id inference_version precision_status estimated_duration_seconds "
        "configured_setup_timeout_seconds setup_timeout_seconds execution_timeout_seconds max_retries retry_budget "
        "estimated_cost estimated_cost_with_retries budget_blocked",
    )
    view["benchmarks"] = _ids(doc.get("benchmarks"))
    view["hardware"] = _fields(doc.get("hardware"), "fleet shape pods zone")
    view["eligibility"] = _fields(doc.get("eligibility"), "approval_required placeable_now requires_preemption")
    view["locality"] = _fields(
        doc.get("locality"), "named_asset_count preferred_cell_count cross_region_transfer_policy"
    )
    view["uncertainties"] = _ids(doc.get("uncertainties"))
    if isinstance(profile := doc.get("profile_evidence"), dict):
        view["profile_evidence"] = _fields(
            profile, "status selected_backend selected_kernel peak_memory_bytes throughput benchmark quality baseline"
        )
    _emit(view, as_json)


@evaluations.command("start")
@click.option("--file", "path", required=True, help=_SPEC_HELP)
@click.option("--confirm", is_flag=True, required=True, help="Approve this exact reviewed spec and its cost.")
@click.option("--idempotency-key", required=True, help="Stable, non-secret key saved before submission.")
@common.json_option("Emit the receipt summary as JSON.")
@click.pass_obj
def start(session: CliSession, path: str, confirm: bool, idempotency_key: str, as_json: bool) -> None:
    """Submit an approved spec; pin inference_version for a saved source."""
    if not confirm or not _identifier(idempotency_key):
        raise click.UsageError("Pass --confirm and a non-secret --idempotency-key (1-200 letters, digits or ._@+-).")
    spec = _spec(session, path, start=True)
    doc = _call(session, "start_evaluation", {"spec": spec}, key=idempotency_key)
    if (
        not _identifier(doc.get("workload_id"))
        or doc.get("state") not in tuple(WorkloadState)
        or doc.get("idempotency_key") != idempotency_key
        or type(doc.get("replayed")) is not bool
    ):
        raise click.ClickException(_RECOVER)
    view = _fields(doc, "workload_id state replayed inference_workflow_id inference_version workflow_id launch_id")
    view["benchmarks"] = _ids(doc.get("benchmarks"))
    _emit(view, as_json)


@evaluations.command("get")
@click.argument("workload_id")
@common.json_option("Emit status and numeric metrics as JSON.")
@click.pass_obj
def get(session: CliSession, workload_id: str, as_json: bool) -> None:
    """Inspect an exact evaluation workload ID. Exit 3 on failed/cancelled."""
    if not _identifier(workload_id) or len(workload_id) > 96:
        raise click.UsageError("Supply the exact evaluation workload ID.")
    doc = _call(session, "get_evaluation", {"workload_id": workload_id})
    if doc.get("workload_id") != workload_id or doc.get("state") not in tuple(WorkloadState):
        raise click.ClickException(_INVALID)
    view = _fields(
        doc,
        "workload_id state tracker tracker_run_id tracker_run_status spend_usd duration_seconds fleet shape pods "
        "inference_workflow_id inference_version workflow_id launch_id truncated",
    )
    tasks = _ids(doc.get("benchmarks"))
    metrics = doc.get("live_metrics")
    missing = _ids(doc.get("missing_benchmarks"))
    if "benchmarks" not in doc and "benchmarks" in _ids(doc.get("omitted")) and isinstance(metrics, dict):
        # A compact score-only response names each task just once.
        tasks = [name for name in metrics if _identifier(name)]
        tasks.extend(name for name in missing if name not in tasks)
    view["benchmarks"] = tasks
    if "missing_benchmarks" in doc:
        view["missing_benchmarks"] = missing
    if isinstance(metrics, dict):
        view["live_metrics"] = {
            name: {k: v for k, v in values.items() if _identifier(k) and type(v) in (int, float)}
            for name, values in metrics.items()
            if name in tasks and isinstance(values, dict)
        }
    _emit(view, as_json)
    if doc["state"] in ("failed", "cancelled"):
        raise click.exceptions.Exit(3)


def register_evaluation_commands(group: click.Group) -> None:
    group.add_command(evaluations)
