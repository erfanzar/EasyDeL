# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Inert attachment plans and step-labelled execution for GCP TPU and SSH hosts."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import ipaddress
import math
import os
import re
import shlex
import subprocess
import sys
import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from eyvan.sdk.commands.common import JsonRenderer

if tp.TYPE_CHECKING:
    from eyvan.capacity.providers.gcp.tpu_nodes import TpuNode, TpuNodeApi

_imp = importlib.import_module
_GCP = "eyvan.capacity.providers.gcp"
_SSH = "eyvan._internal.ssh"
_TPU = f"{_GCP}.tpu_nodes"
_SUP = f"{_GCP}.runtime.supervisor"
_HOST = "eyvan.sdk.commands.gcp_host_access"
_DM = "eyvan.server.local.daemon"
_EP = "eyvan.sdk.client.endpoint"
_JT = "eyvan._internal.json_types"
_BOOT = "eyvan.worker.runtime.native_bootstrap"
_WHEEL = "<local-worker-wheel>"
_REMOTE_WHEEL = "<remote-worker-wheel>"
_MAX_REPLACED_CELLS = 3
_PROJECT = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_ZONE = re.compile(r"^[a-z]+[0-9]?-[a-z]+[0-9]+-[a-z][a-z0-9]*$")
_TOOL_DIAGNOSTIC = re.compile(r"^(ERROR:|ssh:|scp:|kex_exchange|Connection |.*Permission denied|.*Host key)")
_MEMTOTAL = re.compile(r"^MemTotal:\s+(\d+)\s+kB$")
_TRANSIENT_FAILURE_CODES = frozenset({"provider_unavailable", "stockout"})
_DEAD_STATES = ("deleted", "released")
_LAZY_ATTRS: dict[str, str] = {
    "SshTunnelManager": _SSH,
    **dict.fromkeys(("_deploy_native_runtime", "native_worker_wheel_builder"), "eyvan.sdk.commands.runtime"),
}


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if (mod := _LAZY_ATTRS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals().setdefault(name, getattr(_imp(mod), name))


class AttachError(RuntimeError):
    """An attachment step failed without exposing subprocess input or output."""

    def __init__(self, step: str, detail: str, *, refused: bool = False):
        self.step = step
        self.refused = refused
        super().__init__(f"eyvan gcp connect {step.replace('_', ' ')} failed: {detail}")


def _req(bad: bool, step: str, msg: str) -> None:
    if bad:
        raise AttachError(step, msg)


def _runtime_profile(endpoint: tp.Any, *, missing_error: bool = False) -> tuple[Path, tp.Any]:
    path = _imp(_SUP).runtime_profile_path_for(endpoint)
    try:
        return path, _imp(f"{_GCP}.runtime.profile").GcpNativeRuntimeProfileStore(path).load()
    except FileNotFoundError as exc:
        if not missing_error:
            raise
        m = "native GCP runtime profile is missing; run `eyvan runtime init` first"
        raise AttachError("credential", m) from exc


def _resolved_local_agent_endpoint(profile_path: Path) -> tp.Any:
    """Resolve the local loopback cell agent URL for ``profile_path``."""
    ep_cls = _imp(_EP).ControlPlaneEndpoint
    dm = _imp(_DM)
    with contextlib.suppress(ValueError):
        cfg = _imp("eyvan.config").EyvanSettings.from_env().platform_config_path
        ep = _imp("eyvan._internal.platform").load_platform_config(cfg).default_agent_endpoint
        if ep and dm.LocalDaemonTarget.from_endpoint(cand := ep_cls.parse(ep)):
            return cand
    target = str(profile_path.expanduser().resolve())
    for p in sorted(dm.LocalDaemonPaths().resolved_directory.glob("cell-agent-*.pid")):
        with contextlib.suppress(dm.LocalDaemonError, OSError):
            rec = dm.read_owner_only_record(p)
            ok = rec and rec.runtime_profile_path == target and dm.LocalDaemonTarget.from_endpoint(rec.endpoint)
            if ok and dm.process_is_alive(rec.pid):
                return rec.endpoint
    return ep_cls.parse(dm.DEFAULT_LOCAL_CELL_AGENT_URL)


def _runtime_needs_deploy(
    endpoint: tp.Any, *, require_current: bool = False, agent_endpoint: tp.Any = None
) -> str | None:
    """Return why the local runtime cannot serve attached TPUs, or ``None`` when ready."""
    try:
        profile_path, prof = _runtime_profile(endpoint)
    except FileNotFoundError:
        return None
    agent = _resolved_local_agent_endpoint(profile_path) if agent_endpoint is None else agent_endpoint
    caps = _imp(_SUP).HttpCellAgentCapabilitiesProbe(timeout_s=3.0)(agent, prof.agent_shared_secret)
    if caps is not None and caps.capacity_backends:
        if _imp(_TPU).ATTACH_CAPACITY_BACKEND not in caps.capacity_backends:
            return "the local cell agent runs an Eyvan build without attached-TPU support"
        if not require_current:
            return None
    serving = _imp(_DM).serving_source_digest(endpoint)
    caller = _imp("eyvan._internal.build_identity").build_identity().source_digest
    if serving is not None and caller is not None and serving != caller:
        return "the local control plane runs an older Eyvan build than this CLI"
    return None


def _deploy_runtime(endpoint: tp.Any) -> None:
    _attr("_deploy_native_runtime")(endpoint=endpoint, profile_path=_imp(_SUP).runtime_profile_path_for(endpoint))


def _run_gcloud(args: tp.Sequence[str], *, stdin_text: str | None, timeout: float, account: str | None = None) -> tp.Any:
    if account is None:
        return _imp("eyvan.sdk.commands.head")._run_gcloud(args, stdin_text=stdin_text, timeout=timeout)
    from eyvan._internal.subprocess_env import provider_cli_env

    kw: dict[str, tp.Any] = dict(input=stdin_text, check=False, capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["gcloud", *args], env=provider_cli_env(overrides={"CLOUDSDK_CORE_ACCOUNT": account}), **kw)


def _public_ingress(profile: tp.Any, runner: tp.Any) -> tp.Any:
    cls = _imp(f"{_GCP}.native_worker_ingress").GcloudNativeWorkerPublicIngress
    run = functools.partial(runner, stdin_text=None, timeout=300.0)
    return cls(network_tag=profile.native_worker_public_ingress_tag, runner=run)


def _worker_health(endpoint: str, token: str | None) -> None:
    """Verify native-worker health without proxy credentials or redirects."""
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    with _imp("httpx").Client(timeout=5.0, trust_env=False, follow_redirects=False) as client:
        resp = client.get(f"{endpoint}{'/api/v1/health' if token else '/healthz'}", headers=hdrs)
    if resp.status_code != 200:
        raise ValueError("worker health did not return HTTP 200")
    body = resp.json()
    if not _imp(_JT).is_json_object(body) or body.get("status") != "ok" or body.get("runtime") != "native-worker":
        raise ValueError("endpoint did not identify an Eyvan native worker")


def parse_host_resources(text: str) -> tuple[float, float]:
    """Parse ``nproc`` and ``MemTotal`` output into ``(cpus, memory_gib)`` rounded down."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2 or not lines[0].isdigit():
        raise ValueError("host did not report nproc and MemTotal")
    match = _MEMTOTAL.fullmatch(lines[1])
    cpus = int(lines[0])
    if cpus < 1 or match is None or int(match.group(1)) <= 0:
        raise ValueError("host reported unusable CPU or memory figures")
    return float(cpus), math.floor(int(match.group(1)) / (1024 * 1024) * 10) / 10


def _run_ssh(args: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> tp.Any:
    return _imp(_SSH).run_ssh(args, stdin_text=stdin_text, timeout=timeout)


def _ssh_node_reader(destination: tp.Any, options: tp.Any) -> tp.Any:
    cls = _imp(f"{_GCP}.tpu_ssh").SshTpuNodeReader
    return cls(destination, options=options, runner=lambda a, **kw: _run_ssh(a, **kw))


def _port_probe(host: str, port: int, timeout: float) -> str:
    return _imp(_SSH).probe_tcp(host, port, timeout)


def _probe_host_resources(host: str, options: tp.Any = None) -> tuple[float, float]:
    s = _imp(_SSH)
    sel = options or s.SshOptions()
    argv = s.ssh_argv(s.SshDestination.parse(host), "nproc; grep -m1 '^MemTotal:' /proc/meminfo", options=sel)
    res = _run_ssh(argv, stdin_text=None, timeout=sel.command_timeout_s)
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()
        raise ValueError(f"ssh exited {res.returncode}: {tail[-1][:200] if tail else 'no output'}")
    return parse_host_resources(res.stdout)


@dataclass(frozen=True, slots=True)
class AttachAction:
    """One planned local, API, SSH, or gcloud boundary action."""

    step: str
    argv: tuple[str, ...]
    summary: str
    mutates: bool = False
    stdin: bool = False

    def as_document(self) -> dict[str, tp.Any]:
        d: dict[str, tp.Any] = {"step": self.step, "argv": [*self.argv], "command": shlex.join(self.argv)}
        return {**d, "summary": self.summary, "mutates": self.mutates, "stdin": self.stdin}


@dataclass(frozen=True, slots=True)
class AttachPlan:
    """Immutable dry-run/execution plan with no credential or wheel-build side effects."""

    fleet: str
    fleet_path: Path
    fleet_yaml: str
    endpoints: tuple[str, ...]
    actions: tuple[AttachAction, ...]
    node: tp.Any = None
    endpoint_mode: str = "public"
    limitations: tuple[str, ...] = ()
    access: tp.Any = None
    ssh_entry: tp.Any = None
    tunnel_ports: tuple[int, ...] = ()

    def as_document(self) -> dict[str, tp.Any]:
        d: dict[str, tp.Any] = {"dry_run": True, "fleet": self.fleet, "fleet_path": str(self.fleet_path)}
        d |= {"fleet_yaml": self.fleet_yaml, "endpoints": [*self.endpoints]}
        return {**d, "actions": [a.as_document() for a in self.actions], "limitations": [*self.limitations]}

    def render_lines(self) -> tuple[str, ...]:
        lines = [f"Would attach fleet {self.fleet}; no changes made."]
        for i, a in enumerate(self.actions, 1):
            mk = "change" if a.mutates else "read"
            lines += [f"  {i}. [{mk}] {a.step}: {a.summary}", f"      {shlex.join(a.argv)}"]
            if a.stdin:
                lines.append("      stdin: <redacted / supplied only during execution>")
        lims = (f"Limitation: {lim}" for lim in self.limitations)
        return (*lines, *lims, f"Fleet YAML ({self.fleet_path}):", self.fleet_yaml)


@dataclass
class GcpConnector:
    """Plan and execute operator-owned GCP TPU and SSH host attachments."""

    session: tp.Any
    api: TpuNodeApi | None = None
    runner: tp.Any = None
    attached_dir: Path = field(default_factory=lambda: Path("~/.eyvan/attached").expanduser())
    port: int = field(default_factory=lambda: _imp("eyvan.config").EyvanSettings.from_env().native_worker_port)
    clock: tp.Callable[[], float] = field(default_factory=lambda: time.monotonic)
    sleep: tp.Callable[[float], None] = field(default_factory=lambda: time.sleep)
    host_probe: tp.Callable[[str], tuple[float, float]] | None = None
    progress: tp.Callable[[str], tp.ContextManager[tp.Any]] = contextlib.nullcontext
    runtime_check: tp.Callable[..., str | None] | None = None
    runtime_deploy: tp.Callable[[tp.Any], None] | None = None
    layout: tp.Any = field(default_factory=lambda: _imp(_HOST).WorkerLayout())
    ssh_options: tp.Any = field(default_factory=lambda: _imp(_SSH).SshOptions())
    install_concurrency: int = 8
    tunnels: tp.Any = None
    runtime: tp.Any = field(default_factory=lambda: _imp(_HOST).resolve_attach_runtime(defaults=None))
    account: str | None = None

    def _ep(self, host: str) -> str:
        h = host.strip("[]")
        return f"http://{'[' + h + ']' if ':' in h else h}:{self.port}"

    def _dump_yaml(self, name: str, prov: dict[str, tp.Any], cap: str, pname: str, pool: dict[str, tp.Any]) -> str:
        doc = {"version": 1, "name": name, "provider": prov, "executor": "eyvan-native", "capacity_class": cap}
        return _imp("yaml").safe_dump({**doc, "pools": {pname: pool}}, sort_keys=False)

    def _cells(self, status: tp.Any, ignore: frozenset[str] = frozenset()) -> list[dict[str, tp.Any]]:
        is_obj = _imp(_JT).is_json_object
        cells = status.get("cells") if is_obj(status) else None
        return [c for c in cells if is_obj(c) and str(c.get("id")) not in ignore] if isinstance(cells, list) else []

    def _gcloud_runner(self) -> tp.Any:
        return self.runner or (functools.partial(_run_gcloud, account=self.account) if self.account else _run_gcloud)

    def _node_api(self) -> TpuNodeApi:
        if self.api is not None:
            return self.api
        cls = _imp(_TPU).TpuNodeApi
        return cls() if self.account is None else cls.for_account(self.account)

    def resolve(self, *, project: str, name: str, zone: str | None) -> TpuNode:
        """Resolve an exact TPU node incarnation, refusing ambiguous names."""
        try:
            _imp(_TPU).validate_node_name(name)
            if not _PROJECT.fullmatch(project):
                raise ValueError("--project must be a valid GCP project id")
            if zone is not None and not _ZONE.fullmatch(zone):
                raise ValueError("--zone must be a valid GCP zone")
            api = self._node_api()
            if zone:
                node = api.get_node(project, zone, name)
            else:
                nodes, unreach = api.list_nodes(project)
                if len(matches := [n for n in nodes if n.name == name]) > 1:
                    zs = ", ".join(sorted(n.zone for n in matches))
                    raise ValueError(f"TPU name {name!r} is ambiguous across zones: {zs}; pass --zone")
                if unreach:
                    m = f"could not rule out an ambiguous TPU name in unreachable locations: {', '.join(unreach)}; "
                    raise ValueError(f"{m}pass --zone to read the intended node directly")
                node = matches[0] if matches else None
            if node is None:
                raise ValueError(f"TPU {name!r} was not found in {project}; use `eyvan gcp browse`")
            return node
        except Exception as exc:
            raise AttachError("resolve", str(exc)) from exc

    def host_access(
        self, node: tp.Any, *, endpoint_mode: str, ssh_entry: tp.Any = None, entry_worker: int | None = None
    ) -> tp.Any:
        """Build the gcloud or OpenSSH host transport for ``node``."""
        ha = _imp(_HOST)
        if ssh_entry is None:
            return ha.GcloudHostAccess(node, internal=endpoint_mode != "public", runner=self._gcloud_runner())
        if (internal := node.endpoint_ips("internal")) is None:
            raise AttachError("resolve", f"TPU {node.name!r} does not report an internal address for every host")
        try:
            idx = ha.entry_index(node, ssh_entry, entry_worker)
        except ValueError as exc:
            raise AttachError("resolve", str(exc)) from exc
        return ha.SshHostAccess(ssh_entry, internal, idx, options=self.ssh_options, runner=_run_ssh)

    def _tunnel_spec_for(self, n: tp.Any, entry: tp.Any, ports: tp.Sequence[int]) -> tp.Any:
        if (internal := n.endpoint_ips("tunnel")) is None:
            raise AttachError("resolve", f"TPU {n.name!r} does not report an internal address for every host")
        uid = _imp(_TPU).attach_management_uid(project=n.project, zone=n.zone, name=n.name, node_id=n.node_id)
        fn = _imp(f"{_GCP}.tpu_ssh").attach_tunnel_spec
        return fn(management_uid=uid, entry=entry, internal_ips=internal, worker_port=self.port, local_ports=ports)

    def plan_tpu(
        self,
        node: tp.Any,
        *,
        fleet: str | None = None,
        endpoint_mode: str = "public",
        ssh_entry: tp.Any = None,
        entry_worker: int | None = None,
    ) -> AttachPlan:
        """Build an inert attachment plan from a read-only TPU node observation."""
        tpu = _imp(_TPU)
        ha = _imp(_HOST)
        n = node
        em = endpoint_mode
        _req(n.state != "READY", "resolve", f"TPU {n.name!r} is {n.state}, not READY; wait for READY before connecting")
        if n.health not in (None, "HEALTHY"):
            raise AttachError("resolve", f"TPU {n.name!r} has health {n.health}; refuse to install on an unhealthy node")
        shape_ok = _imp("eyvan.capacity.hardware_catalog").shape_for(n.accelerator_type) is not None
        _req(not shape_ok, "resolve", f"unknown catalog shape {n.accelerator_type!r}; update Eyvan's hardware catalog")
        _req(em not in tpu.ENDPOINT_MODES, "plan", f"--endpoint-mode must be one of {', '.join(tpu.ENDPOINT_MODES)}")
        _req(em == "tunnel" and ssh_entry is None, "plan", "tunnel endpoints need an SSH entry host; pass --ssh HOST")
        _req((ips := n.endpoint_ips(em)) is None, "resolve", f"TPU {n.name!r} lacks {em} addresses for every host")
        name = fleet or tpu.attach_fleet_name(project=n.project, zone=n.zone, name=n.name)
        path = self._fleet_path(name)
        access = self.host_access(n, endpoint_mode=em, ssh_entry=ssh_entry, entry_worker=entry_worker)
        opts: dict[str, tp.Any] = {"tpu_node": n.name, "tpu_node_id": n.node_id, "endpoint_mode": em}
        tports: tuple[int, ...] = ()
        if ssh_entry is not None:
            opts |= {tpu.OPTION_SSH_ENTRY: ssh_entry.target, tpu.OPTION_WORKER_PORT: self.port}
        elif self.account is not None:
            opts[tpu.OPTION_GCLOUD_ACCOUNT] = self.account
        if em == "tunnel":
            tports = ha.tunnel_ports_for(path, len(ips))
            opts[tpu.OPTION_TUNNEL_PORTS] = [*tports]
            eps = tuple(f"http://127.0.0.1:{p}" for p in tports)
        else:
            eps = tuple(self._ep(ip) for ip in ips)
        pool: dict[str, tp.Any] = {"kind": "tpu", "accelerator_type": n.accelerator_type, "provider_options": opts}
        pool |= {"capacity_backend": tpu.ATTACH_CAPACITY_BACKEND, "min_workers": 1, "max_workers": 1}
        if rt_doc := ha.runtime_document(self.runtime):
            pool["runtime"] = rt_doc
        prov = {"type": "gcp", "project": n.project, "region": n.region, "zone": n.zone}
        fy = self._dump_yaml(name, prov, n.capacity_class.value, n.accelerator_type, pool)
        scmd = self._secret_command()
        hc = access.host_count
        ex = access.exec_argv
        acts = [AttachAction("ssh_check", ex(w, "true"), f"Host {w}: check SSH login") for w in range(hc)]

        def a(step: str, argv: tp.Any, summary: str, mut: bool = False, stdin: bool = False) -> None:
            acts.append(AttachAction(step, argv, summary, mut, stdin))

        if em == "public" and ssh_entry is None:
            ing = ("GcloudNativeWorkerPublicIngress.ensure", n.project, n.network or "default", str(self.port))
            a("ingress", ing, "Resolve laptop IPv4; describe/create/update only its managed /32 worker-port rule", True)
            tag = ("gcloud", *self._tag_update_args(n, "<profile-worker-tag>"))
            a("tag", tag, "Add the ingress tag without replacing existing tags", True)
        a("wheel_build", ("native_worker_wheel_builder",), "Build this Eyvan's worker wheel locally", True)
        copies = access.copy_argvs(_WHEEL, self.layout.staging_dir)
        one = "Copy the locally built wheel to every host"
        for i, cp in enumerate(copies):
            a("wheel_scp", cp, one if len(copies) == 1 else f"Host {i}: copy the locally built wheel", True)
        for w in range(hc):
            a("worker_secret", ex(w, scmd), f"Host {w}: deliver token on stdin into a root-owned 0600 file", True, True)
            il = f"Host {w}: install {_REMOTE_WHEEL}; configure/restart native-worker systemd unit"
            a("worker_install", ex(w, "sudo -n bash -s"), il, True, True)
        if ssh_entry is not None and em == "tunnel":
            tl = f"Hold {len(tports)} local port(s) open to every host's worker through {ssh_entry.target}; "
            ta = self._tunnel_spec_for(n, ssh_entry, tports).argv()
            a("tunnel", ta, f"{tl}the cell agent restarts it when it dies", True)
        all_acts = (*acts, *self._tail_actions(path, name, eps))
        return AttachPlan(name, path, fy, eps, all_acts, n, em, (), access, ssh_entry, tports)

    def find_tpu_by_address(
        self, host: str, *, project: str | None = None, zone: str | None = None
    ) -> tuple[TpuNode | None, str, tuple[str, ...]]:
        """Look up the TPU VM owning an IP literal, returning ``(node, mode, notes)``."""
        tpu = _imp(_TPU)
        tpu_err = (tpu.TpuApiError, tpu.TpuNodeParseError)
        try:
            addr = str(ipaddress.ip_address(host.rsplit("@", 1)[-1].strip("[]")))
        except ValueError:
            return None, "public", ()
        api = self._node_api()
        notes = []
        try:
            projects = (project,) if project else tuple(p.project_id for p in api.list_projects())
        except tpu_err as exc:
            return None, "public", (f"could not list GCP projects to check whether {addr} is a TPU VM: {exc}",)
        found: dict[tuple[str, str, str], tuple[TpuNode, str]] = {}
        for pid in projects:
            try:
                nodes, unreach = api.list_nodes(pid, zone=zone or "-")
            except tpu_err as exc:
                notes.append(f"could not read TPU VMs in {pid}: {exc}")
                continue
            if unreach:
                notes.append(f"unreachable TPU locations in {pid}: {', '.join(unreach)}")
            for n in nodes:
                if h := next((h for h in n.hosts if addr in (h.external_ip, h.internal_ip)), None):
                    found[(n.project, n.zone, n.name)] = (n, "public" if h.external_ip == addr else "internal")
        if len(found) > 1:
            owners = ", ".join("/".join(k) for k in sorted(found))
            raise AttachError("resolve", f"{addr} belongs to more than one TPU VM ({owners}); use --tpu NAME --zone Z")
        return (*next(iter(found.values())), tuple(notes)) if found else (None, "public", tuple(notes))

    def discover_over_ssh(self, destination: tp.Any) -> tuple[tp.Any, int | None] | None:
        """Query ``destination`` over SSH for TPU metadata and node description."""
        tpu = _imp(_TPU)
        reader = _ssh_node_reader(destination, self.ssh_options)
        try:
            ident = reader.identity()
            node = None if ident is None else reader.get_node(ident.project, ident.zone, ident.name)
        except (tpu.TpuApiError, tpu.TpuNodeParseError) as exc:
            raise AttachError("probe", f"could not read {destination.target} over SSH: {exc}") from exc
        if ident is None:
            return None
        if node is None:
            loc = f"{ident.project}/{ident.zone}"
            m = f"{destination.target} reports TPU {ident.name!r} in {loc}, but gcloud on it cannot find that node"
            raise AttachError("resolve", m)
        return node, ident.worker_id

    def endpoint_mode_for(self, node: tp.Any) -> str:
        return _imp(_HOST).choose_endpoint_mode(node, port=self.port, probe=_port_probe)

    def plan_ssh(
        self,
        host: str,
        *,
        cpus: float | None = None,
        memory_gib: float | None = None,
        fleet: str | None = None,
        capacity_class: str = "reserved",
        region: str = "onprem",
        notes: tuple[str, ...] = (),
    ) -> AttachPlan:
        """Build a plan to adopt one prepared CPU host via ``onprem-ssh``."""
        try:
            dest = _imp(_SSH).SshDestination.parse(host)
        except ValueError as exc:
            m = f"--ssh must be [user@]host without options, paths or shell syntax ({exc})"
            raise AttachError("plan", m) from exc
        if cpus is None or memory_gib is None:
            try:
                p_cpus, p_mem = (self.host_probe or _probe_host_resources)(dest.target)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                m = f"could not read CPU and memory over SSH from {dest.target} ({exc}); "
                raise AttachError("probe", f"{m}check SSH access or pass --cpus and --memory-gib") from exc
            cpus, memory_gib = (p_cpus if cpus is None else cpus), (p_mem if memory_gib is None else memory_gib)
        bad_res = not math.isfinite(cpus) or not math.isfinite(memory_gib) or cpus <= 0 or memory_gib <= 0
        _req(bad_res, "plan", "--ssh requires positive finite --cpus and --memory-gib describing the host")
        if capacity_class not in ("reserved", "on_demand"):
            raise AttachError("plan", "onprem-ssh never reports Spot; choose reserved or on_demand")
        name = fleet or f"ssh-{hashlib.sha256(dest.target.encode()).hexdigest()[:12]}"
        path = self._fleet_path(name)
        eps = (self._ep(dest.host),)
        opts = {"hosts": [dest.target], "worker_port": self.port, "state_dir": self.layout.state_dir}
        pool: dict[str, tp.Any] = {"kind": "cpu", "machine_type": "operator-owned", "capacity_backend": "onprem-ssh"}
        pool |= {"min_workers": 1, "max_workers": 1, "resources": {"CPU": cpus, "MEMORY_GIB": memory_gib}}
        pool["provider_options"] = opts
        lim = (
            "SSH attachment requires an already-prepared native worker and an onprem-ssh agent with SSH access. "
            "It does not install software, create ingress, or distribute GCP credentials. "
            "Health checks liveness only; the agent's configured authentication is checked during fleet readiness."
        )
        fy = self._dump_yaml(name, {"type": "onprem-ssh", "region": region}, capacity_class, "host", pool)
        acts = self._tail_actions(path, name, eps, "/healthz")
        return AttachPlan(name, path, fy, eps, acts, limitations=(lim, *notes))

    def _recheck_tpu(self, plan: AttachPlan) -> None:
        n = plan.node
        tpu = _imp(_TPU)
        rerun = "; rerun `eyvan gcp connect`"
        if plan.ssh_entry is None:
            cur = self.resolve(project=n.project, zone=n.zone, name=n.name)
        else:
            try:
                cur = _ssh_node_reader(plan.ssh_entry, self.ssh_options).get_node(n.project, n.zone, n.name)
            except (tpu.TpuApiError, tpu.TpuNodeParseError) as exc:
                raise AttachError("resolve", str(exc)) from exc
            _req(cur is None, "resolve", f"TPU {n.name!r} no longer exists{rerun}")
        _req(cur.node_id != n.node_id, "resolve", f"TPU was recreated under the same name{rerun}")
        same = (cur.state, cur.accelerator_type, cur.capacity_class, cur.endpoint_ips(plan.endpoint_mode))
        want = ("READY", n.accelerator_type, n.capacity_class, n.endpoint_ips(plan.endpoint_mode))
        changed = cur.health not in (None, "HEALTHY") or same != want
        _req(changed, "resolve", f"TPU state, shape, class or endpoints changed after planning{rerun}")

    def up(self, plan: AttachPlan, *, timeout: float = 300.0) -> dict[str, tp.Any]:
        """Execute an attachment plan and wait for fleet readiness."""
        _req(not math.isfinite(timeout) or timeout <= 0, "plan", "--timeout must be a positive finite number")
        quiet = type("_Q", (JsonRenderer,), {"emit": lambda self, value: None})()
        svc = _imp("eyvan.sdk.commands.fleets").FleetCommandService(self.session, renderer=quiet)
        cfg_cls = _imp("eyvan.capacity.fleet_config").EyvanFleetConfig
        cfg = self._step("fleet_validate", lambda: cfg_cls.model_validate(_imp("yaml").safe_load(plan.fleet_yaml)))
        self._step("fleet_validate", lambda: svc.apply_request(cfg))
        self._step("fleet_apply", lambda: svc.require_apply_endpoint(plan.fleet))
        self._step("fleet_write", lambda: self._check_fleet_path(plan))
        token: str | None = None
        n = plan.node
        if n is not None:
            self._ensure_runtime_supports_attach(require_current=plan.ssh_entry is not None)
        self._step("fleet_apply", lambda: svc.ensure_local_runtime(cfg))
        if n is not None:
            # Applying the fleet is privileged. Check before changing ingress or installing workers.
            identity = self._step("fleet_apply", lambda: self.session.client.request("GET", "/api/v1/session"))
            permissions = identity.get("global_permissions") if isinstance(identity, dict) else None
            if not isinstance(permissions, list) or "manage_fleet" not in permissions:
                raise AttachError("fleet_apply", "attaching a TPU requires manage_fleet permission")
            with self.progress(f"Checking TPU {n.name} is still READY"):
                self._recheck_tpu(plan)
            _, prof = self._step("credential", lambda: _runtime_profile(self.session.base_url, missing_error=True))
            uid = _imp(_TPU).attach_management_uid(project=n.project, zone=n.zone, name=n.name, node_id=n.node_id)
            token = _imp(_BOOT).derive_native_worker_token(prof.native_worker_root_secret, uid, provider_generation=1)
            self._install_tpu(plan, prof, token)
            if plan.endpoint_mode == "tunnel":
                with self.progress(f"Opening an SSH tunnel to {len(plan.tunnel_ports)} worker(s)"):
                    try:
                        spec = self._tunnel_spec_for(n, plan.ssh_entry, plan.tunnel_ports)
                        (self.tunnels or _attr("SshTunnelManager")()).ensure(spec)
                    except (_imp(_SSH).SshError, OSError, ValueError) as exc:
                        raise AttachError("tunnel", str(exc)) from exc
        w_errs = (_imp("httpx").HTTPError, ValueError, OSError)
        with self.progress(f"Waiting for the Eyvan worker on {len(plan.endpoints)} host(s)"):

            def _ok(ep: str) -> bool:
                _worker_health(ep, token)
                return True

            for ep in plan.endpoints:
                m = f"timed out waiting for native worker at {ep}"
                self._poll(timeout, "worker_health", functools.partial(_ok, ep), m, w_errs)
        self._step("fleet_write", lambda: self._write_fleet(plan))
        stale: frozenset[str] = frozenset()
        with contextlib.suppress(Exception):
            prev = self.session.client.request("GET", f"/api/v1/fleets/{plan.fleet}")
            stale = frozenset(str(c["id"]) for c in self._cells(prev) if "id" in c and c.get("state") in _DEAD_STATES)
        akw: tp.Any = dict.fromkeys(("generated_payload", "selected", "autoscale_cache_dir", "idempotency_key"))
        akw |= {"dry_run": False, "as_json": True}
        with self.progress(f"Applying fleet {plan.fleet}"):
            self._step("fleet_apply", lambda: svc.apply(cfg, **akw))
        with self.progress("Waiting for the fleet to become ready") as phase:
            try:
                cells = self._wait_fleet(plan.fleet, timeout, phase, stale)
            except AttachError as exc:
                if exc.refused:
                    with contextlib.suppress(Exception):
                        hdrs = {"Idempotency-Key": f"cli-gcp-connect-release-{plan.fleet}"}
                        self.session.client.request("DELETE", f"/api/v1/fleets/{plan.fleet}", headers=hdrs)
                raise
        res: dict[str, tp.Any] = {"fleet": plan.fleet, "fleet_path": str(plan.fleet_path), "ready": True, "cells": cells}
        return {**res, "submit": f'init(fleet="{plan.fleet}")', "limitations": [*plan.limitations]}

    def _install_tpu(self, plan: AttachPlan, profile: tp.Any, token: str) -> None:
        boot = _imp(_BOOT)
        n = plan.node
        access = plan.access
        assert n is not None and access is not None
        hc = access.host_count
        cmd = functools.partial(self._cmd, access=access)
        try:
            tasks = [functools.partial(cmd, "ssh_check", access.exec_argv(w, "true")) for w in range(hc)]
            self._parallel(f"Checking SSH login on {hc} host(s)", tasks)
        except AttachError as exc:
            detail = str(exc).split(" failed: ", 1)[-1]
            hint = ""
            if "permission denied" in detail.casefold():
                h1 = " The host refuses this machine's SSH key: make sure a key this machine holds is accepted "
                hint = f"{h1}on every host (the guest agent installs project and instance ssh-keys)."
            m = f"cannot log in to {n.name} over SSH: {detail}. Nothing was changed.{hint}"
            raise AttachError("ssh_check", m) from exc
        if plan.endpoint_mode == "public" and plan.ssh_entry is None:
            with self.progress(f"Opening worker port {self.port} to this machine"):
                ikw = {"project": n.project, "network": n.network, "port": self.port}
                tag = self._step("ingress", lambda: _public_ingress(profile, self._gcloud_runner()).ensure(**ikw))
                if tag not in n.tags:
                    self._cmd("tag", self._tag_update_args(n, tag), noop=True)
        builder = self._step("wheel_build", _attr("native_worker_wheel_builder"))
        try:
            with self.progress("Building the Eyvan worker package"):
                wheel = self._step("wheel_build", builder.build)
            bad_w = not wheel.is_file() or not re.fullmatch(r"[A-Za-z0-9_.+!-]+\.whl", wheel.name)
            _req(bad_w, "wheel_build", "builder did not return a valid wheel file")
            copies = access.copy_argvs(str(wheel), self.layout.staging_dir)
            self._parallel(f"Copying it to {hc} host(s)", [functools.partial(cmd, "wheel_scp", a) for a in copies])
            lay = self.layout
            rt = self.runtime
            pkg = f"{lay.staging_dir.rstrip('/')}/{wheel.name}"
            kw: dict[str, tp.Any] = {"package": pkg, "port": self.port, "state_dir": lay.state_dir}
            kw |= {"worker_secret_file": lay.secret_file, "runtime_env": rt.env or None, "runtime_python": rt.python}
            kw |= {"runtime_setup": boot.render_native_runtime_setup(rt), "runtime_container": rt.container}
            script = self._step("worker_install", functools.partial(boot.build_native_worker_startup_script, **kw))
            scmd = self._secret_command()

            def inst(w: int) -> None:
                cmd("worker_secret", access.exec_argv(w, scmd), stdin=token)
                cmd("worker_install", access.exec_argv(w, "sudo -n bash -s"), stdin=script)

            insts = [functools.partial(inst, w) for w in range(hc)]
            self._parallel(f"Installing the Eyvan worker on {hc} host(s)", insts)
        finally:
            self._step("wheel_build", builder.close)

    def _parallel(self, label: str, tasks: tp.Sequence[tp.Callable[[], None]]) -> None:
        with self.progress(label) as phase:
            if len(tasks) == 1:
                return tasks[0]()
            errors: list[Exception | None] = [None] * len(tasks)
            with ThreadPoolExecutor(max_workers=max(1, min(self.install_concurrency, len(tasks)))) as pool:
                futs = {pool.submit(t): i for i, t in enumerate(tasks)}
                for done, fut in enumerate(as_completed(futs), 1):
                    try:
                        fut.result()
                    except Exception as exc:
                        errors[futs[fut]] = exc
                    if hasattr(phase, "update"):
                        phase.update(f"{done}/{len(tasks)} hosts")
            if not (failed := [(i, e) for i, e in enumerate(errors) if e is not None]):
                return
            idx, err = failed[0]
            if not isinstance(err, AttachError):
                raise err
            detail = str(err).split(" failed: ", 1)[-1]
            scope = f"{len(failed)} of {len(tasks)} hosts failed; host {idx}" if len(failed) > 1 else f"host {idx}"
            raise AttachError(err.step, f"{detail} ({scope})") from err

    def _cmd(self, step: str, argv: tp.Any, access: tp.Any = None, stdin: str | None = None, noop: bool = False) -> None:
        try:
            runner = access.run if access is not None else self._gcloud_runner()
            res = runner(argv, stdin_text=stdin, timeout=self.ssh_options.command_timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            m = f"command could not complete ({type(exc).__name__}); inspect the host without sharing credentials"
            raise AttachError(step, m) from exc
        if res.returncode == 0:
            return
        if stdin is not None:
            m = f"command exited {res.returncode}; captured output withheld because it may contain credentials"
            raise AttachError(step, m)
        lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
        p_hit = next((ln for ln in reversed(lines) if "permission denied" in ln.casefold()), "")
        detail = p_hit or next((ln for ln in reversed(lines) if _TOOL_DIAGNOSTIC.match(ln)), "")
        if noop and "no fields would change" in detail.casefold():
            return
        shown = detail[:300] if detail else "no tool diagnostic; other output withheld"
        raise AttachError(step, f"command exited {res.returncode}: {shown}")

    def _poll(self, timeout: float, step: str, fn: tp.Any, msg: tp.Any, ign: tuple[type[Exception], ...] = ()) -> tp.Any:
        deadline = self.clock() + timeout
        while True:
            with contextlib.suppress(*ign):
                if (res := fn()) is not None:
                    return res
            if self.clock() >= deadline:
                raise AttachError(step, msg() if callable(msg) else msg) from None
            self.sleep(min(1.0, max(deadline - self.clock(), 0)))

    def _ensure_runtime_supports_attach(self, *, require_current: bool = False) -> None:
        ep = _imp(_EP).ControlPlaneEndpoint.parse(self.session.base_url)
        if not ep.is_loopback:
            return
        sel = self.runtime_check if self.runtime_check is not None else _runtime_needs_deploy
        check = functools.partial(sel, require_current=True) if require_current else sel
        with self.progress("Checking the local Eyvan runtime"):
            if (reason := self._step("runtime", lambda: check(ep))) is None:
                return
        deploy = self.runtime_deploy if self.runtime_deploy is not None else _deploy_runtime
        with self.progress(f"Updating the local Eyvan runtime ({reason})"):
            try:
                deploy(ep)
            except Exception as exc:
                m = f"{reason}, and redeploying it failed ({type(exc).__name__}: {str(exc)[:200]}); "
                raise AttachError("runtime", f"{m}run `eyvan runtime deploy --yes`, then retry") from exc
            self.session.refresh_loopback_identity()
        if (after := self._step("runtime", lambda: check(ep))) is not None:
            raise AttachError("runtime", f"{after} even after redeploying; run `eyvan runtime deploy --yes`")

    def _refusal(self, rows: list[dict[str, tp.Any]]) -> str | None:
        for c in rows:
            d = c.get("unavailable_detail")
            code = c.get("provider_failure_code")
            rsn = c.get("unavailable_reason")
            ok_d = isinstance(d, str) and bool(d) and ("invalid configuration" in d or rsn == "provider_failure")
            if c.get("state") == "unavailable" and ok_d and (code is None or str(code) not in _TRANSIENT_FAILURE_CODES):
                return f"{c.get('id', '?')}: {d}"
        if len(rep := [c for c in rows if c.get("state") in _DEAD_STATES]) >= _MAX_REPLACED_CELLS:
            ds = {str(c.get("unavailable_detail") or c.get("unavailable_reason") or "no reason recorded") for c in rep}
            return f"{len(rep)} cells were created and lost ({'; '.join(sorted(ds))[:300]})"
        return None

    def _wait_fleet(self, fleet: str, timeout: float, phase: tp.Any, ign: frozenset[str]) -> list[str]:
        states = "no cell observed (unknown)"

        def probe() -> list[str] | None:
            nonlocal states
            status = self._step("fleet_ready", lambda: self.session.client.request("GET", f"/api/v1/fleets/{fleet}"))
            if not (rows := self._cells(status, ign)):
                return None
            live = [c for c in rows if c.get("state") not in _DEAD_STATES]
            states = ", ".join(f"{c.get('id', '?')}={c.get('state', 'unknown')}" for c in (live or rows))
            if live and all(c.get("state") == "ready" for c in live):
                return [str(c.get("id", "?")) for c in live]
            if (ref := self._refusal(rows)) is not None:
                m = f"the control plane refused fleet {fleet!r}: {ref}; "
                tail = "the fleet was released (the TPU and its worker are untouched)"
                raise AttachError("fleet_ready", f"{m}{tail}", refused=True)
            if hasattr(phase, "update"):
                phase.update(states)
            return None

        tmsg = f"timed out waiting for fleet {fleet!r}; cell state: {{}}; inspect `eyvan status {fleet}`"
        return self._poll(timeout, "fleet_ready", probe, lambda: tmsg.format(states))

    def _fleet_path(self, fleet: str) -> Path:
        try:
            _imp("eyvan.capacity.fleet_config").validate_fleet_name(fleet)
        except ValueError as exc:
            raise AttachError("plan", str(exc)) from exc
        return self.attached_dir / f"{fleet}.yaml"

    @staticmethod
    def _check_fleet_path(plan: AttachPlan) -> bool:
        if plan.fleet_path.is_symlink():
            raise ValueError("refusing a symlink fleet YAML destination")
        if not plan.fleet_path.exists() or (existing := plan.fleet_path.read_text()) == plan.fleet_yaml:
            return False
        yaml = _imp("yaml")

        def ident(text: str) -> tuple[tp.Any, ...] | None:
            with contextlib.suppress(yaml.YAMLError):
                doc = yaml.safe_load(text)
                if isinstance(doc, dict) and isinstance(pools := doc.get("pools"), dict):
                    rows = []
                    for k, p in sorted(pools.items()):
                        p = p if isinstance(p, dict) else {}
                        o = p["provider_options"] if isinstance(p.get("provider_options"), dict) else {}
                        h = tuple(o["hosts"]) if isinstance(o.get("hosts"), list) else None
                        rows.append((str(k), p.get("capacity_backend"), o.get("tpu_node"), o.get("tpu_node_id"), h))
                    return (doc.get("name"), tuple(rows))
            return None

        if (cur := ident(existing)) is None or cur != ident(plan.fleet_yaml):
            m = f"fleet YAML {plan.fleet_path} already exists for a different attachment; choose --fleet NAME"
            raise ValueError(m)
        return True

    @staticmethod
    def _write_fleet(plan: AttachPlan) -> None:
        replace = GcpConnector._check_fleet_path(plan)
        plan.fleet_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if replace:
            tmp = plan.fleet_path.with_name(f".{plan.fleet_path.name}.tmp")
            tmp.write_text(plan.fleet_yaml)
            os.chmod(tmp, 0o600)
            tmp.replace(plan.fleet_path)
            return
        try:
            with plan.fleet_path.open("x") as stream:
                stream.write(plan.fleet_yaml)
        except FileExistsError:
            if GcpConnector._check_fleet_path(plan):
                GcpConnector._write_fleet(plan)

    def _step(self, step: str, action: tp.Callable[[], tp.Any]) -> tp.Any:
        try:
            return action()
        except AttachError:
            raise
        except Exception as exc:
            ok = step in ("fleet_validate", "fleet_write") and isinstance(exc, ValueError)
            raise AttachError(step, str(exc) if ok else type(exc).__name__) from exc

    def _tag_update_args(self, node: tp.Any, tag: str) -> tuple[str, ...]:
        base = ("compute", "tpus", "tpu-vm", "update", node.name, "--zone", node.zone, "--project", node.project)
        return (*base, "--add-tags", tag, "--quiet")

    def _secret_command(self) -> str:
        s = self.layout.secret_file
        d = self.layout.secret_file.rsplit("/", 1)[0] or "/"
        p1 = f"set -eu; install -d -o root -g root -m 0700 {d}; umask 077; cat > {s}; "
        return f"sudo -n sh -c {shlex.quote(f'{p1}chown root:root {s}; chmod 0600 {s}')}"

    def _tail_actions(
        self, path: Path, name: str, eps: tuple[str, ...], hp: str = "/api/v1/health"
    ) -> tuple[AttachAction, ...]:
        act = AttachAction
        hl = "Verify every host identifies as a native worker"
        al = "Prepare the local runtime, apply fleet and activate its context"
        rl = "Poll until the fleet cell is ready or report its last state"
        h = tuple(act("worker_health", ("GET", f"{e}{hp}"), hl) for e in eps)
        w = act("fleet_write", ("write", str(path)), "Persist public fleet YAML (no credential)", True)
        a = act("fleet_apply", ("FleetCommandService.apply", name), al, True)
        r = act("fleet_ready", ("GET", f"/api/v1/fleets/{name}"), rl)
        return (*h, w, a, r)


__all__ = ("AttachError", "AttachPlan", "GcpConnector")
