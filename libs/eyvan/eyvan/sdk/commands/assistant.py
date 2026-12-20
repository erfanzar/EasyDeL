# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan ask``, ``eyvan size`` and ``eyvan requests``: the fleet assistant from the CLI."""

from __future__ import annotations

import json
import sys
import typing as tp
import uuid
from pathlib import Path

import click

from eyvan.sdk.commands import common

if tp.TYPE_CHECKING:
    from eyvan.sdk.commands.state import CliSession

_opt = click.option
_POS = click.IntRange(min=1)
requests_group = click.Group("requests", help="Capacity and approval requests to the fleet admins (team mode).")
assistant_group = click.Group("assistant", help="The fleet assistant's LLM providers.")
providers_group = click.Group("providers", help="LLM providers fleet admins configure; everyone picks one in chat.")
chats_group = click.Group("chats", help="Your saved assistant chats (only you can see them).")
common.register_all(assistant_group, providers_group, chats_group)


def _req(method: str, path: str, session: CliSession, **kw: tp.Any) -> dict[str, tp.Any]:
    payload = session.client.request(method, path, **kw)
    if not isinstance(payload, dict):
        raise click.ClickException("the plane returned an unexpected answer")
    return payload


def _objs(value: object) -> list[dict[str, tp.Any]]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def _provider_id(session: CliSession, name_or_id: str) -> str:
    rows = _objs(_req("GET", "/api/v1/assistant/providers", session).get("providers"))
    for row in rows:
        if row.get("id") == name_or_id or str(row.get("name", "")).lower() == name_or_id.lower():
            return str(row["id"])
    names = ", ".join(str(r.get("name")) for r in rows) or "none"
    raise click.ClickException(f"no assistant provider named {name_or_id!r}; available: {names}")


def _read_key(key_stdin: bool) -> str | None:
    if key_stdin:
        return sys.stdin.read().strip() or None
    if not sys.stdin.isatty():
        return None
    val = click.prompt("API key (empty for none)", hide_input=True, default="", show_default=False)
    return str(val).strip() or None


def _stream_turn(session: CliSession, body: dict[str, tp.Any], *, live: bool) -> dict[str, tp.Any]:
    done = None
    conv_id = None
    in_text = False
    streamed = False
    for raw in session.client.stream_lines("POST", "/api/v1/assistant/chat/stream", json=body):
        try:
            ev = json.loads(raw) if raw.strip() else None
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")
        if in_text and live and kind in ("step", "tool_call", "error", "done"):
            click.echo()
            in_text = False
        if kind == "start":
            conv_id = ev.get("conversation_id")
            if live:
                click.secho(f"· {ev.get('model')} thinking…", dim=True, err=True)
        elif kind == "text":
            in_text, streamed = True, streamed or live
            if live:
                click.echo(str(ev.get("delta", "")), nl=False)
        elif kind == "error":
            raise click.ClickException(f"the assistant failed: {ev.get('detail')}")
        elif kind == "done":
            done = {k: v for k, v in ev.items() if k != "type"}
        elif live and kind == "step" and int(ev.get("step") or 1) > 1:
            click.secho(f"· step {ev['step']}/{ev.get('max_steps')}", dim=True, err=True)
        elif live and kind == "tool_call":
            a = ev.get("arguments")
            s = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in a.items()) if isinstance(a, dict) else ""
            click.secho(f"→ {ev.get('name')}({s if len(s) <= 80 else s[:79] + '…'})", fg="cyan", err=True)
        elif live and kind == "tool_result":
            ok = bool(ev.get("ok"))
            click.secho(f"  {'✓' if ok else '✗'} {ev.get('name')}", fg="green" if ok else "red", err=True)
    if done is None:
        raise click.ClickException("the assistant stream ended without an answer")
    if in_text and live:
        click.echo()
    return {**done, "conversation_id": conv_id, "_streamed_text": streamed}


@click.command("ask")
@click.argument("question", nargs=-1, required=True)
@common.scope_options()
@_opt("--provider")
@_opt("--model")
@_opt("--chat", "conversation_id")
@_opt("--yes", is_flag=True)
@common.json_option("Emit the raw assistant turn as JSON.")
@_opt("--quiet", is_flag=True)
@click.pass_obj
def ask(session: CliSession, question: tuple[str, ...], **opts: tp.Any) -> None:
    """Ask the fleet assistant (sizing, which fleet, quota, why a job waits)."""
    st = session.client.request("GET", "/api/v1/assistant/status")
    if not (isinstance(st, dict) and st.get("enabled")):
        raise click.ClickException("no assistant provider configured; run `eyvan assistant providers add`")
    pid = _provider_id(session, opts["provider"]) if opts["provider"] is not None else None
    msg = " ".join(question).strip()
    body = common.scoped_params(session, org_id=opts["org_id"], project_id=opts["project_id"], message=msg)
    body.update(common.compact_params(provider_id=pid, model=opts["model"], conversation_id=opts["conversation_id"]))
    as_json = bool(opts["as_json"])
    quiet = bool(opts["quiet"])
    yes = bool(opts["yes"])
    p = _stream_turn(session, body, live=not (quiet or as_json))
    streamed = bool(p.pop("_streamed_text", False))
    if as_json:
        return common.emit_json(p)
    if quiet or not streamed:
        click.echo(str(p.get("reply", "")).strip())
    if p.get("conversation_id") and not quiet:
        click.secho(f"\n(chat {p['conversation_id']}; continue with --chat)", dim=True, err=True)
    for r in _objs(p.get("requests")):
        click.echo(f"\nfiled request {r['id']} ({r['kind']}): {r['summary']}")
    for pl in _objs(p.get("plans")):
        b: dict[str, tp.Any] = pl["budget"] if isinstance(pl.get("budget"), dict) else {}
        caps = f"{b.get('max_jobs')} jobs / {b.get('max_chip_hours')} chip-hours / {b.get('max_wall_seconds')} s"
        hdr = f"\nproposed research plan {pl.get('id')} ({pl.get('title')}): {pl.get('jobs_planned')} jobs"
        click.echo(f"{hdr}, budget {caps}\nnothing runs until you review and approve the plan in the dashboard")
    for d in _objs(p.get("drafts")):
        spec = json.dumps(d.get("spec", {}), indent=2, sort_keys=True)
        click.echo(f"\ndraft workload in {d['org_id']}/{d['project_id']}:\n{spec}")
        if not (yes or (sys.stdin.isatty() and click.confirm("Submit this workload?", default=False))):
            click.echo("not submitted")
            continue
        hdrs = {"Idempotency-Key": f"assistant-draft-{uuid.uuid4().hex}"}
        sub = session.client.request("POST", "/api/v1/workloads", json=d, headers=hdrs)
        click.echo(f"submitted {sub.get('id') if isinstance(sub, dict) else None}")


@click.command("size")
@_opt("--config", "config_path", type=click.Path(exists=True, dir_okay=False))
@_opt("--parameters", type=float)
@_opt("--trainer", type=click.Choice(("pretrain", "sft", "dpo", "orpo", "grpo", "inference")))
@_opt("--dtype", type=click.Choice(("bfloat16", "float16", "float32")))
@_opt("--optimizer", type=click.Choice(("adamw", "adafactor", "lion", "sgd", "none")))
@_opt("--seq", "sequence_length", type=_POS)
@_opt("--batch", "global_batch_size", type=_POS)
@_opt("--lora-rank", "lora_rank", type=_POS)
@_opt("--num-generations", "num_generations", type=_POS)
@_opt("--generation-tokens", type=click.IntRange(min=0))
@common.json_option()
@click.pass_obj
def size(session: CliSession, config_path: str | None, parameters: float | None, as_json: bool, **opts: tp.Any) -> None:
    """Estimate TPU memory for a job and the smallest slice that fits."""
    body = common.compact_params(parameters=parameters, **opts)
    if config_path is not None:
        body["model_config"] = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if "model_config" not in body and "parameters" not in body:
        raise click.UsageError("pass --config CONFIG.json or --parameters N")
    p = _req("POST", "/api/v1/assistant/size", session, json=body)
    if as_json:
        return common.emit_json(p)
    if not isinstance(est := p.get("estimate"), dict):
        raise click.ClickException("the plane returned an unexpected answer")
    rows = _objs(p.get("fits"))
    fits = [f"  {f['accelerator_type']:<14} {f['per_chip_gib']} GiB/chip of {f['hbm_per_chip_gib']}" for f in rows]
    rec = p.get("recommended") or "nothing in the candidate list fits"
    common.emit_lines([f"{p['parameters']:,} parameters; total {est['total_gib']} GiB", *fits, f"recommended: {rec}"])


@requests_group.command("file")
@click.argument("kind", type=click.Choice(("capacity", "approval")))
@click.argument("summary")
@common.scope_options()
@click.pass_obj
def requests_file(session: CliSession, kind: str, summary: str, org_id: str | None, project_id: str | None) -> None:
    """File a request to the fleet admins."""
    body = common.scoped_params(session, org_id=org_id, project_id=project_id, kind=kind, summary=summary)
    click.echo(f"filed {_req('POST', '/api/v1/team/requests', session, json=body)['id']}")


@requests_group.command("withdraw")
@click.argument("request_id")
@_opt("--note", default="")
@click.pass_obj
def requests_withdraw(session: CliSession, request_id: str, note: str) -> None:
    """Withdraw your own open request. This cancels a workload held by that request."""
    url = f"/api/v1/team/requests/{request_id}/resolve"
    session.client.request("POST", url, json={"resolution": "withdrawn", "note": note})
    click.echo(f"{request_id} withdrawn")


@requests_group.command("approve")
@click.argument("request_id")
@_opt("--note", default="")
def _dashboard_decision(request_id: str, note: str) -> None:
    """Review and decide in the dashboard, not with a CLI token."""
    raise click.ClickException(f"Review {request_id} in the dashboard under Assistant → Requests as a fleet admin.")


requests_group.add_command(_dashboard_decision, "decline")


def _add_list(method: str, path: str, grp: click.Group, name: str, key: str, empty: str | None = None) -> None:
    def _cmd(session: CliSession, as_json: bool, state: str | None = None) -> None:
        p = _req(method, path, session, params={"state": state} if state else None)
        if as_json:
            return common.emit_json(p)
        lines: list[str] = []
        for r in _objs(p.get(key)):
            if key == "requests":
                lines.append(f"{r['id']}  {r['state']:<9} {r['kind']:<9} {r['subject']:<16} {r['summary']}")
            elif key == "providers":
                ex = ""
                if "base_url" in r:
                    st = "enabled" if r.get("enabled") else "disabled"
                    ex = f"  {r['base_url']}  {st}  {'key set' if r.get('has_api_key') else 'no key'}"
                ms = ", ".join(str(i) for i in r.get("models") or [])
                lines.append(f"{r['id']}  {r['name']:<20} models: {ms} (default {r.get('default_model')}){ex}")
            elif key == "presets":
                needs = "sign-in or key" if r.get("sign_in") else ("key" if r.get("key_required") else "no key")
                lines.append(f"{r['id']:<16} {r['label']:<34} {needs:<15} {r.get('base_url') or '(you give the URL)'}")
            else:
                ts = str(r.get("updated_at", ""))[:16]
                n = r.get("message_count", 0)
                lines.append(f"{r['id']}  {ts}  {n:>3} msgs  {r['title']}")
        if lines:
            common.emit_lines(lines)
        elif empty is not None:
            click.echo(empty)

    fn: tp.Any = common.json_option()(click.pass_obj(_cmd))
    if key == "requests":
        fn = _opt("--state", type=click.Choice(("open", "approved", "declined", "withdrawn")))(fn)
    grp.command(name, help=f"List {key}.")(fn)


def _add_del(
    method: str, tmpl: str, grp: click.Group, name: str, arg: str, verb: str, help_text: str, prov: bool = False
) -> None:
    @grp.command(name, help=help_text)
    @click.argument(arg)
    @click.pass_obj
    def _cmd(session: CliSession, **kw: str) -> None:
        t = _provider_id(session, kw[arg]) if prov else kw[arg]
        session.client.request(method, tmpl.format(t=t))
        click.echo(f"{verb} {t}")


_add_list("GET", "/api/v1/team/requests", requests_group, "list", "requests", "no requests")
_add_list(
    "GET", "/api/v1/assistant/providers", providers_group, "list", "providers", "no assistant providers configured"
)
_add_list("GET", "/api/v1/assistant/presets", providers_group, "presets", "presets")
_add_list("GET", "/api/v1/assistant/conversations", chats_group, "list", "conversations", "no saved chats")
_add_del(
    "DELETE",
    "/api/v1/assistant/providers/{t}",
    providers_group,
    "remove",
    "provider",
    "removed",
    "Remove a provider (fleet admins).",
    True,
)
_add_del(
    "DELETE",
    "/api/v1/assistant/conversations/{t}",
    chats_group,
    "delete",
    "conversation_id",
    "deleted",
    "Delete one of your chats.",
)


def _prov_common(fn: tp.Any) -> tp.Any:
    fn = _opt("--default-model")(_opt("--key-stdin", is_flag=True)(fn))
    return _opt("--url", "base_url")(_opt("--models")(fn))


@providers_group.command("models")
@_opt("--preset", "preset_id")
@_opt("--url", "base_url")
@_opt("--provider")
@_opt("--key-stdin", is_flag=True)
@click.pass_obj
def providers_models(session: CliSession, **opts: tp.Any) -> None:
    """Ask a provider which models it serves (fleet admins)."""
    if opts["provider"] is not None:
        body: dict[str, tp.Any] = {"provider_id": _provider_id(session, opts["provider"])}
    elif opts["preset_id"] is None and opts["base_url"] is None:
        raise click.UsageError("give --preset, --url or --provider")
    else:
        key = _read_key(opts["key_stdin"])
        body = common.compact_params(preset=opts["preset_id"], base_url=opts["base_url"], api_key=key)
    p = _req("POST", "/api/v1/assistant/models/discover", session, json=body)
    if p.get("detail"):
        click.echo(f"note: {p['detail']} ({p.get('source')} list)", err=True)
    click.echo("\n".join(str(i) for i in p.get("models") or []) or "no models")


@providers_group.command("add")
@click.argument("name", required=False)
@_opt("--preset")
@_opt("--max-steps", type=click.IntRange(1, 20), default=6, show_default=True)
@_opt("--disabled", is_flag=True)
@_prov_common
@click.pass_obj
def providers_add(session: CliSession, **opts: tp.Any) -> None:
    """Add a provider (fleet admins). The key is never shown again."""
    if opts["preset"] is None and not (opts["name"] and opts["base_url"] and opts["models"]):
        raise click.UsageError("give --preset ID, or NAME with --url and --models")
    body: dict[str, tp.Any] = {"max_steps": opts["max_steps"], "enabled": not opts["disabled"]}
    body.update({k: opts[k] for k in ("preset", "name", "base_url", "default_model") if opts[k]})
    if opts["models"]:
        body["models"] = [m.strip() for m in opts["models"].split(",") if m.strip()]
    if key := _read_key(opts["key_stdin"]):
        body["api_key"] = key
    c = _req("POST", "/api/v1/assistant/providers", session, json=body)
    click.echo(f"added {c['id']} ({c['name']}); key {'set' if c.get('has_api_key') else 'not set'}")


@providers_group.command("update")
@click.argument("provider")
@_opt("--name")
@_opt("--max-steps", type=click.IntRange(1, 20))
@_opt("--enable/--disable", "enabled", default=None)
@_opt("--set-key", is_flag=True)
@_opt("--clear-key", is_flag=True)
@_prov_common
@click.pass_obj
def providers_update(session: CliSession, provider: str, **opts: tp.Any) -> None:
    """Change a provider (fleet admins); stored key is kept unless set or cleared."""
    body = common.compact_params(**{k: opts[k] for k in ("name", "base_url", "default_model", "max_steps", "enabled")})
    if opts["models"] is not None:
        body["models"] = [m.strip() for m in opts["models"].split(",") if m.strip()]
    if opts["clear_key"]:
        body["clear_api_key"] = True
    elif opts["set_key"] or opts["key_stdin"]:
        if not (key := _read_key(opts["key_stdin"])):
            raise click.UsageError("no key was entered")
        body["api_key"] = key
    u = _req("PUT", f"/api/v1/assistant/providers/{_provider_id(session, provider)}", session, json=body)
    click.echo(f"updated {u['id']} ({u['name']})")


@chats_group.command("show")
@click.argument("conversation_id")
@common.json_option()
@click.pass_obj
def chats_show(session: CliSession, conversation_id: str, as_json: bool) -> None:
    """Print one saved chat with the tools each answer used."""
    p = _req("GET", f"/api/v1/assistant/conversations/{conversation_id}", session)
    if as_json:
        return common.emit_json(p)
    click.secho(str(p.get("title", "")), bold=True)
    for msg in _objs(p.get("messages")):
        click.echo()
        if msg.get("role") == "user":
            click.secho(f"you: {msg.get('content', '')}", fg="cyan")
            continue
        for item in _objs(msg.get("trace")):
            click.secho(f"  {'✓' if item.get('ok') else '✗'} {item.get('name')}", dim=True)
        err = msg.get("error")
        if err:
            click.secho(f"assistant failed: {err}", fg="red")
        else:
            click.echo(str(msg.get("content", "")))


@chats_group.command("rename")
@click.argument("conversation_id")
@click.argument("title", nargs=-1, required=True)
@click.pass_obj
def chats_rename(session: CliSession, conversation_id: str, title: tuple[str, ...]) -> None:
    """Rename one of your chats."""
    r = _req("PUT", f"/api/v1/assistant/conversations/{conversation_id}", session, json={"title": " ".join(title)})
    click.echo(f"renamed {r['id']}: {r['title']}")


def register_assistant_commands(group: click.Group) -> None:
    """Attach ask/size/requests/assistant to the CLI root."""
    from eyvan.sdk.commands.assistant_claude_code import claude_code_group

    assistant_group.add_command(claude_code_group)
    common.register_all(group, ask, size, requests_group, assistant_group)


__all__ = ("register_assistant_commands",)
