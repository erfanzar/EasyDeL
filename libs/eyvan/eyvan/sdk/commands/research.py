# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan research``: propose, approve, watch and stop budgeted research plans."""

from __future__ import annotations

import json
import time
import typing as tp
from pathlib import Path

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

TERMINAL_STATES = frozenset({"finished", "stopped", "failed", "over_budget"})
_PLAN_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_TIMEOUT = click.FloatRange(min=0, max=30 * 86_400)


def _req(method: str, path: str, session: CliSession, **kwargs: tp.Any) -> dict[str, tp.Any]:
    payload = session.client.request(method, path, **kwargs)
    if not isinstance(payload, dict):
        raise click.ClickException("the plane returned an unexpected answer")
    return payload


def _objects(value: object) -> list[dict[str, tp.Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _spent_line(plan: dict[str, tp.Any]) -> str:
    b, s = (v if isinstance(v := plan.get(k), dict) else {} for k in ("budget", "spent"))
    ch = float(s.get("chip_hours", 0) or 0)
    rnd = int(plan.get("current_round", 0) or 0) + 1
    jobs = f"{s.get('jobs_submitted', 0)}/{b.get('max_jobs', '?')}"
    return f"jobs {jobs}, chip-hours {ch:.2f}/{b.get('max_chip_hours', '?')}, round {rnd}"


def _show(plan: dict[str, tp.Any]) -> None:
    owner = f"{plan.get('subject')} in {plan.get('org_id')}/{plan.get('project_id')}"
    lines = [f"{plan.get('id')}  {plan.get('state')}  {plan.get('title')}", f"  owner {owner}", f"  {_spent_line(plan)}"]
    if plan.get("stop_reason"):
        lines.append(f"  stop reason: {plan['stop_reason']}")
    if jobs := _objects(plan.get("jobs")):
        lines.append("  jobs:")
        for j in jobs:
            detail = j.get("workload_id") or j.get("error") or ""
            why = f" ({j['failure_reason']})" if j.get("failure_reason") else ""
            lines.append(f"    [{j.get('index')}] r{j.get('round')} {j.get('state'):<13} {j.get('name')} {detail}{why}")
    if notes := _objects(plan.get("notes")):
        lines.extend(["  notes:", *(f"    {n.get('t')} {n.get('kind')}: {n.get('text')}" for n in notes[-10:])])
    common.emit_lines(lines)


@click.group("research")
def research() -> None:
    """Budgeted research plans: approve jobs and a budget once; the plane runs and iterates them as you."""


def _add_action(method: str, path: str, name: str, desc: str, fmt: str | None = None, with_reason: bool = False) -> None:
    def cb(session: CliSession, plan_id: str, as_json: bool, reason: str = "") -> None:
        p = _req(method, path.format(plan_id=plan_id), session, **({"json": {"reason": reason}} if with_reason else {}))
        if as_json:
            return common.emit_json(p)
        if fmt is None:
            _show(p)
        else:
            click.echo(fmt.format(id=p["id"], state=p["state"], spent=_spent_line(p)))

    fn: tp.Any = common.json_option("Emit the plan as JSON.")(click.pass_obj(cb))
    if with_reason:
        fn = click.option("--reason", default="", help="Why you are stopping it.")(fn)
    research.command(name, help=desc)(click.argument("plan_id")(fn))


@research.command("list")
@click.option("--state", help="Only plans in this state (proposed, running, finished, ...).")
@common.json_option("Emit the result as JSON.")
@click.pass_obj
def research_list(session: CliSession, state: str | None, as_json: bool) -> None:
    """Your research plans (fleet admins see everyone's)."""
    payload = _req("GET", "/api/v1/research/plans", session, params={"state": state} if state else None)
    if as_json:
        return common.emit_json(payload)
    rows = _objects(payload.get("plans"))
    lines = (f"{r['id']}  {r['state']:<11} {r['subject']:<14} {r['title']}  ({_spent_line(r)})" for r in rows)
    click.echo("\n".join(lines) or "no research plans")


_APPROVE_FMT = "approved {id} ({spent}); follow it with: eyvan research watch {id}"
_add_action("GET", "/api/v1/research/plans/{plan_id}", "show", "One plan: jobs, spend, notes.")
_add_action(
    "POST",
    "/api/v1/research/plans/{plan_id}/approve",
    "approve",
    "Approve on a standalone development plane. Team and OIDC users must review and approve in the dashboard.",
    _APPROVE_FMT,
)
_add_action("POST", "/api/v1/research/plans/{plan_id}/stop", "stop", "Stop a plan now.", "{id} is {state}", True)


@research.command("propose")
@click.option("--file", "plan_file", required=True, type=_PLAN_FILE, help="Plan document (YAML or JSON).")
@common.scope_options(org_help="Organization override.", project_help="Project override.")
@common.json_option("Emit the proposed plan as JSON.")
@click.pass_obj
def research_propose(sess: CliSession, plan_file: Path, **opts: tp.Any) -> None:
    """Propose a plan. Nothing runs until the owner reviews and approves it."""
    import yaml

    try:
        body = (json.loads if plan_file.suffix.lower() == ".json" else yaml.safe_load)(plan_file.read_text("utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(f"could not read research plan {plan_file}: {exc}") from None
    if not isinstance(body, dict):
        raise click.ClickException(f"research plan {plan_file} must be a mapping with title, jobs and budget")
    org = opts["org_id"] or body.get("org_id")
    proj = opts["project_id"] or body.get("project_id")
    sc = sess.workload_scope(org_id=org, project_id=proj)
    plan = _req("POST", "/api/v1/research/plans", sess, json=body | {"org_id": sc.org_id, "project_id": sc.project_id})
    if opts["as_json"]:
        return common.emit_json(plan)
    _show(plan)
    click.echo(f"\nproposed; review the jobs and budget for {plan['id']} in the dashboard before approving")


@research.command("watch")
@click.argument("plan_id")
@click.option("--interval", type=click.FloatRange(min=0.1, max=3600), default=10.0, show_default=True)
@click.option("--timeout", type=_TIMEOUT, default=24 * 3600.0, show_default=True, help="Stop watching after N seconds.")
@common.json_option("Emit the final plan as JSON.")
@click.pass_obj
def research_watch(session: CliSession, plan_id: str, interval: float, timeout: float, as_json: bool) -> None:
    """Poll a plan until it ends (bounded by --timeout); prints each state change and new note."""
    deadline = time.monotonic() + timeout
    seen = 0
    last_line = ""
    while True:
        plan = _req("GET", f"/api/v1/research/plans/{plan_id}", session)
        if not as_json:
            notes = _objects(plan.get("notes"))
            seen, fresh = len(notes), notes[seen:] if len(notes) >= seen else notes
            common.emit_lines(f"{n.get('t')} {n.get('kind')}: {n.get('text')}" for n in fresh)
            if (line := f"[{plan.get('state')}] {_spent_line(plan)}") != last_line:
                click.echo(line)
                last_line = line
        if (st := plan.get("state")) in TERMINAL_STATES:
            return common.emit_json(plan) if as_json else None
        if time.monotonic() + interval > deadline:
            raise click.ClickException(f"stopped watching after {timeout:g}s; {plan_id} is still {st} on the plane")
        time.sleep(interval)


def register_research_commands(group: click.Group) -> None:
    """Attach ``eyvan research`` to the CLI root."""
    group.add_command(research)


__all__ = ("register_research_commands",)
