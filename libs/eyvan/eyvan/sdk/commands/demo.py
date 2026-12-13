# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A disposable loopback demo using real Eyvan APIs and a local worker."""

from __future__ import annotations

import os
import secrets
import socket
import threading
import time
import typing as tp
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from eyvan.sdk.commands import common


def _sample_callable() -> dict[str, int]:
    """Executed by the worker, not by the CLI that submits it."""
    import os

    return {"value": sum(range(10)), "worker_pid": os.getpid()}


@contextmanager
def _serve_loopback(factory: tp.Callable[[str], tp.Any]) -> tp.Iterator[str]:
    """Reserve a real loopback socket before starting the server; always close it."""
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(factory(endpoint), log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("the demo's loopback server did not start")
                time.sleep(0.02)
            yield endpoint
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("the demo's loopback server did not stop cleanly")


def run_demo(*, timeout: float = 45) -> dict[str, tp.Any]:
    """Run one callable on a disposable local fleet, without saved-context discovery."""
    from eyvan._internal.platform import EyvanPlatformConfig
    from eyvan.artifacts import EyvanManagedArtifactStore
    from eyvan.capacity import fleet_config, fleet_state
    from eyvan.config import EyvanSettings
    from eyvan.records import CapacityClass
    from eyvan.sdk import ClientIdentity, EyvanCallableSubmitter, EyvanClient, execution, job_receipt, lifecycle
    from eyvan.sdk.client import jobs, transport
    from eyvan.server.api.app import create_app as mk
    from eyvan.server.persistence import InMemoryRepository
    from eyvan.worker.agent import app, service

    with TemporaryDirectory(prefix="eyvan-demo-") as directory, ExitStack() as stack:
        root = Path(directory)
        secret = secrets.token_urlsafe(32)
        go = stack.enter_context
        srv = _serve_loopback
        cfg_kw: dict[str, tp.Any] = {"capacity_backend": "local", "execution_backend": "native-local"}
        cfg_kw |= {"agent_shared_secret": secret, "bootstrap_token": secret, "allow_insecure_artifact_http": True}
        cfg_kw |= {"agent_state_dir": str(root / "agent"), "artifact_store_uri": str(root / "artifacts")}
        cfg_kw |= {"artifact_token_key": secrets.token_urlsafe(32), "trusted_callable_projects": ("default/default",)}
        s = EyvanSettings(**cfg_kw, scheduler_interval_s=0.1, cell_reconcile_interval_s=0.1)
        state = fleet_state.FleetStateStore(fleet_state.LocalBackend(root / "fleet.json"))
        agent = service.CellAgentService(settings=s, state=state)
        agent_url = go(srv(lambda _: app.create_agent_app(agent, s)))
        pl = EyvanPlatformConfig(default_agent_endpoint=agent_url)
        rp = InMemoryRepository()
        api_url = go(srv(lambda ep: mk(settings=replace(s, public_url=ep), repository=rp, platform_config=pl)))
        ident = ClientIdentity(token=secret)
        client = go(EyvanClient(base_url=api_url, identity=ident))
        api_tx = transport.SyncApiTransport(api_url, identity=ident)
        stack.callback(api_tx.client.close)
        pool = {"kind": "cpu", "capacity_backend": "local", "machine_type": "cpu", "min_workers": 1, "max_workers": 1}
        pool |= {"resources": {"cpu": 1, "memory_gib": 1}, "agent_endpoint": agent_url}
        doc = {"version": 1, "name": "demo", "provider": {"type": "local", "region": "local"}, "capacity_class": "spot"}
        cfg = fleet_config.EyvanFleetConfig.model_validate(doc | {"executor": "native-local", "pools": {"cpu": pool}})
        api_tx.mutate("PUT", "/api/v1/fleets/demo", json={"pools": cfg.pool_payloads()}, idempotency_key="demo-fleet")
        store = EyvanManagedArtifactStore(client, org_id="default", project_id="default")
        out = job_receipt.JobTerminalOutput(stream=StringIO())
        sub: tp.Any = EyvanCallableSubmitter(client, store, terminal_output=out)
        ctx_kw: dict[str, tp.Any] = {"fleet": "demo", "org_id": "default", "project_id": "default", "base_url": api_url}
        ctx = execution.ExecutionContext(**ctx_kw, artifact_store=store, submitter=sub)
        spec: tp.Any = jobs.CpuConfig(capacity_class=CapacityClass.SPOT)
        job = execution.execute(spec, context=ctx, workspace=False)(_sample_callable).submit()
        try:
            result = job.result(timeout=timeout)
        except BaseException:
            if job.status() not in lifecycle.TERMINAL_STATES:
                job.cancel()
                job.wait(timeout=10)
            raise
        if result["value"] != 45 or result["worker_pid"] == os.getpid():
            raise RuntimeError("demo did not return the expected result from a separate worker")
        base = {"mode": "local-loopback", "state": "succeeded", "workload_id": job.id, "result": result}
        meta = {"runner_pid": os.getpid(), "control_plane_url": api_url, "agent_url": agent_url}
        return base | meta | {"cloud_resources_created": 0}


@click.command("demo")
@common.json_option("Emit the result and cleanup receipt as JSON.")
@click.option("--timeout", type=click.FloatRange(min=0.1, max=600), default=45, show_default=True)
def demo(as_json: bool, timeout: float) -> None:
    """Run a disposable CPU callable through a private loopback fleet; no cloud access."""
    try:
        report = run_demo(timeout=timeout)
    except Exception as error:
        raise click.ClickException(str(error)) from error
    if as_json:
        return common.emit_json(report)
    val = report["result"]["value"]
    pid = report["result"]["worker_pid"]
    click.echo(f"Eyvan demo succeeded: result={val} from worker PID {pid}")
    click.echo("The private loopback API, agent and temporary state have been cleaned up. No cloud resources created.")


def register_demo_commands(group: click.Group) -> None:
    """Attach ``eyvan demo`` to the CLI root."""
    group.add_command(demo)
