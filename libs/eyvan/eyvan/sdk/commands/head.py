# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Provision, inspect, roll back, and tear down an Eyvan control-plane head on GCP."""

from __future__ import annotations

import importlib
import json
import re
import shlex
import sys
import time
import typing as tp
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from pathlib import Path

import click

from eyvan.sdk.commands.common import FleetConfigLoader, emit_json, emit_lines, json_option

if tp.TYPE_CHECKING:
    import subprocess

    from eyvan._internal.json_types import JsonObject
    from eyvan.capacity.fleet_config import EyvanFleetConfig

_LAZY_ATTRS: dict[str, str] = {
    "CONTROL_PLANE_CA_FILE_ENV": "eyvan._internal.plane_tls",
    "HEAD_CONTROL_PLANE_CA_PATH": "eyvan._internal.plane_tls",
    "Confirm": "rich.prompt",
    "NODE_CONTEXT_PATH": "eyvan.sdk.node",
    "autoscale_console": "eyvan.sdk.commands.autoscale",
    "is_interactive": "eyvan.sdk.commands.autoscale",
}


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if name == "BOOTSTRAP_CALLABLE_PROJECT":
        from eyvan.sdk.contexts import DEFAULT_ORG_ID, DEFAULT_PROJECT_ID

        value: tp.Any = f"{DEFAULT_ORG_ID}/{DEFAULT_PROJECT_ID}"
    elif (mod := _LAZY_ATTRS.get(name)) is not None:
        value = getattr(importlib.import_module(mod), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_ATTRS, "BOOTSTRAP_CALLABLE_PROJECT"})


BOOTSTRAP_EGRESS_MODES: tuple[str, ...] = ("cloud-nat", "private-google-access", "public-internet")
HEAD_MANAGED_LABEL_KEY = "eyvan-managed"
HEAD_MANAGED_LABEL_VALUE = "control-plane-head"
HEAD_FLEET_LABEL_KEY = "eyvan-head-fleet"
HEAD_FIREWALL_DESCRIPTION_PREFIX = "eyvan-control-plane-head:v1"
IAP_TCP_FORWARDING_RANGE = "35.235.240.0/20"
UNRESOLVED_SOURCE_RANGES = "<internal-subnet-ranges>"
DEFAULT_HEAD_MACHINE_TYPE = "e2-standard-4"
DEFAULT_HEAD_PORT = 8080
DEFAULT_HEAD_BOOT_DISK_GB = 50
DEFAULT_HEAD_IMAGE_FAMILY = "ubuntu-2404-lts-amd64"
DEFAULT_HEAD_IMAGE_PROJECT = "ubuntu-os-cloud"
DEFAULT_HEAD_PACKAGE = "eyvan"
STAGED_WHEEL_PACKAGE = "@staged-wheel"
DEFAULT_HEAD_EGRESS = "cloud-nat"
DEFAULT_COMMAND_TIMEOUT_S = 600.0
DEFAULT_SSH_READY_ATTEMPTS = 20
DEFAULT_SSH_READY_DELAY_S = 15.0
HEAD_ENVIRONMENT_PATH = "/etc/eyvan/head.env"
PLATFORM_CONFIG_PATH = "/etc/eyvan/platform.yaml"
HEAD_TLS_DIR = "/etc/eyvan/tls"
HEAD_TLS_CA_KEY_PATH = "/etc/eyvan/tls/ca.key"
HEAD_TLS_CERT_PATH = "/etc/eyvan/tls/server.pem"
HEAD_TLS_KEY_PATH = "/etc/eyvan/tls/server.key"
HEAD_BOOTSTRAP_PATH = "/opt/eyvan/head-bootstrap.sh"
HEAD_VENV_PATH = "/opt/eyvan/venv"
HEAD_DASHBOARD_DIR = "/opt/eyvan/dashboard"
HEAD_SUBMITTER_DIR = "/opt/eyvan/submit"
HEAD_PYTHON_DIR = "/opt/eyvan/python"
HEAD_WHEEL_DIR = "/opt/eyvan/wheels"
HEAD_PREVIOUS_WHEEL_DIR = "/opt/eyvan/wheels/previous"
HEAD_WHEEL_RETENTION = 2
HEAD_SERVICE_NAME = "eyvan-head.service"
HEAD_AGENT_SERVICE_NAME = "eyvan-head-agent.service"
HEAD_SERVICE_SETTLE_S = 12
HEAD_AGENT_PORT = 8090
HOST_PLANE_SECRET_KEYS = frozenset({"EYVAN_ARTIFACT_TOKEN_KEY", "EYVAN_DATABASE_URL", "EYVAN_METRICS_TOKEN"})
_ENV_PRESENT = "eyvan-head-env-present"
_ENV_ABSENT = "eyvan-head-env-absent"
_WHEEL_PLACEHOLDER = "<staged-worker-wheel>"
_PROJECT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_RESOURCE_NAME_PATTERN = re.compile(r"^[a-z](?:[-a-z0-9]{0,61}[a-z0-9])?$")
_REGION_PATTERN = re.compile(r"^[a-z]+[0-9]?-[a-z]+[0-9]+$")
_ZONE_PATTERN = re.compile(r"^[a-z]+[0-9]?-[a-z]+[0-9]+-[a-z][a-z0-9]*$")
_INTERNAL_SUPERNET_CIDRS = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")

HeadStep = StrEnum(
    "HeadStep",
    "INSTANCE_LOOKUP INSTANCE_CREATE INSTANCE_ADDRESS SUBNET_LOOKUP FIREWALL_LOOKUP FIREWALL_CREATE SECRET_LOOKUP "
    "CONFIGURE STAGE_WORKER_PACKAGE WORKER_PACKAGE_GENERATION STAGE_WHEEL STAGE_DASHBOARD INSTALL BOOTSTRAP MIGRATE "
    "SERVICE_START SERVICE_VERIFY INSTANCE_DELETE FIREWALL_DELETE",
)


class HeadError(RuntimeError):
    """Base failure carrying the step that did not complete."""

    def __init__(self, step: HeadStep, detail: str):
        self.step = step
        self.detail = detail
        super().__init__(f"eyvan head {step.value.replace('_', ' ')} failed: {detail}")


class HeadCommandError(HeadError):
    """A gcloud command failed and its diagnostic is preserved."""


class HeadOwnershipError(HeadError):
    """A resource with the expected name exists and Eyvan does not own it."""


class HeadIngressError(HeadError):
    """Control-plane ingress could not be restricted to internal VPC ranges."""


class HeadCommandRunner(tp.Protocol):
    """Typed subprocess boundary for every gcloud command a head issues."""

    def __call__(
        self, args: tp.Sequence[str], *, stdin_text: str | None, timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


def _run_gcloud(args: tp.Sequence[str], *, stdin_text: str | None, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run one bounded gcloud command without inheriting the terminal."""
    import subprocess

    from eyvan._internal.subprocess_env import provider_cli_env

    kw: dict[str, tp.Any] = dict(input=stdin_text, check=False, capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["gcloud", *args], env=provider_cli_env(), **kw)


def _invoke_gcloud(
    runner: HeadCommandRunner, step: HeadStep, args: tp.Sequence[str], **kw: tp.Any
) -> subprocess.CompletedProcess[str]:
    """Invoke ``runner`` and translate process failures to ``HeadCommandError``."""
    import subprocess

    try:
        return runner(args, stdin_text=kw.get("stdin"), timeout=kw["timeout"])
    except FileNotFoundError as exc:
        raise HeadCommandError(step, "gcloud is not installed or is not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise HeadCommandError(step, kw["msg"]) from exc
    except OSError as exc:
        raise HeadCommandError(step, f"could not start gcloud: {exc}") from exc


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_num(
    v: object, message: str, *, integer: bool = False, lo: float = 0, hi: float | None = None, strict: bool = False
) -> None:
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)):
        raise ValueError(message)
    _require((v > lo if strict else v >= lo) and (hi is None or v <= hi), message)


def _doc(obj: object, keys: str, **extra: tp.Any) -> dict[str, tp.Any]:
    return {**{k: getattr(obj, k) for k in keys.split()}, **extra}


def _private_network(value: str, *, field_name: str) -> tp.Any:
    import ipaddress

    try:
        net = ipaddress.ip_network(value.strip(), strict=False)
    except ValueError as exc:
        raise ValueError(f"{field_name} {value!r} is not an IPv4 CIDR range") from exc
    if not isinstance(net, ipaddress.IPv4Network):
        raise ValueError(f"{field_name} {value!r} must be IPv4")
    if any(net.subnet_of(ipaddress.IPv4Network(c)) for c in _INTERNAL_SUPERNET_CIDRS):
        return net
    raise ValueError(f"{field_name} {value!r} is not an internal VPC range ({', '.join(_INTERNAL_SUPERNET_CIDRS)})")


@dataclass(frozen=True, slots=True)
class HeadSpec:
    """Complete, validated specification for one control-plane head."""

    fleet: str
    project: str
    region: str
    zone: str
    machine_type: str = DEFAULT_HEAD_MACHINE_TYPE
    port: int = DEFAULT_HEAD_PORT
    network: str = "default"
    subnetwork: str | None = None
    egress: str = DEFAULT_HEAD_EGRESS
    image_family: str = DEFAULT_HEAD_IMAGE_FAMILY
    image_project: str = DEFAULT_HEAD_IMAGE_PROJECT
    boot_disk_size_gb: int = DEFAULT_HEAD_BOOT_DISK_GB
    package: str = STAGED_WHEEL_PACKAGE
    service_account: str | None = None
    database_url: str | None = None
    artifact_store_uri: str | None = None
    oidc_issuer: str | None = None
    oidc_audience: str = "eyvan"
    trusted_callable_projects: tuple[str, ...] = ()
    allow_insecure_artifact_http: bool = False
    submitter_python: str | None = None
    source_ranges: tuple[str, ...] = ()
    iap_ssh: bool = True
    spot: bool = False
    team: bool = False

    @property
    def stages_wheel(self) -> bool:
        return self.package == STAGED_WHEEL_PACKAGE

    @property
    def instance_name(self) -> str:
        return f"{self.fleet}-head"

    @property
    def network_tag(self) -> str:
        return f"{self.fleet}-head"

    @property
    def firewall_rule_name(self) -> str:
        return f"{self.instance_name}-api"

    @property
    def ssh_firewall_rule_name(self) -> str:
        return f"{self.instance_name}-iap-ssh"

    @property
    def has_external_address(self) -> bool:
        return self.egress == "public-internet"

    @property
    def labels(self) -> dict[str, str]:
        return {HEAD_MANAGED_LABEL_KEY: HEAD_MANAGED_LABEL_VALUE, HEAD_FLEET_LABEL_KEY: self.fleet}

    @property
    def firewall_description(self) -> str:
        return f"{HEAD_FIREWALL_DESCRIPTION_PREFIX}:{self.fleet}"

    @property
    def resource_names(self) -> dict[str, str]:
        base = dict(instance=self.instance_name, network_tag=self.network_tag, firewall_rule=self.firewall_rule_name)
        return {**base, "ssh_firewall_rule": self.ssh_firewall_rule_name} if self.iap_ssh else base

    def host_install_spec(self) -> HostInstallSpec:
        """Return the host-local installer settings for this head."""
        target = f"{HEAD_WHEEL_DIR}/*.whl" if self.stages_wheel else shlex.quote(self.package)
        return HostInstallSpec(self.port, target, self.stages_wheel, local_database=self.database_url is None)

    def __post_init__(self) -> None:
        py = self.submitter_python
        db = self.database_url
        modes = ", ".join(BOOTSTRAP_EGRESS_MODES)
        py_ok = py is None or (isinstance(py, str) and bool(re.fullmatch(r"3\.(?:11|12|13)(?:\.[0-9]+)?", py)))
        _require(py_ok, "Eyvan submitters require Python 3.11 through 3.13")
        _require(self.zone.startswith(f"{self.region}-"), f"zone {self.zone!r} is not in region {self.region!r}")
        _require(self.egress in BOOTSTRAP_EGRESS_MODES, f"egress {self.egress!r} must be one of: {modes}")
        db_msg = "an external control-plane database URL must use a postgresql driver"
        _require(db is None or db.startswith("postgresql"), db_msg)
        _require(len(self.instance_name) <= 63, f"fleet name {self.fleet!r} is too long to derive a head instance name")
        for attr, pat, label in (
            ("fleet", _RESOURCE_NAME_PATTERN, "fleet name"),
            ("project", _PROJECT_ID_PATTERN, "project"),
            ("region", _REGION_PATTERN, "region"),
            ("zone", _ZONE_PATTERN, "zone"),
            ("network", _RESOURCE_NAME_PATTERN, "network"),
        ):
            val = getattr(self, attr)
            ok = isinstance(val, str) and val == val.strip() and bool(pat.fullmatch(val))
            _require(ok, f"{label} {val!r} is not a valid GCP name")
        _check_num(self.port, "control-plane port must be between 1 and 65535", integer=True, lo=1, hi=65535)
        gb_msg = "boot disk size must be a positive integer number of GB"
        _check_num(self.boot_disk_size_gb, gb_msg, integer=True, strict=True)
        names = ("database_url", "artifact_store_uri", "oidc_issuer", "oidc_audience", "package")
        items = [(v, n.replace("_", " ")) for n in names if (v := getattr(self, n)) is not None]
        bad_sh = "(quotes, backslashes, backticks, dollar signs, and whitespace are refused)"
        for val, label in (*items, *((v, "trusted callable project") for v in self.trusted_callable_projects)):
            _require(isinstance(val, str) and bool(val.strip()), f"{label} must be a non-empty string")
            sh_msg = f"{label} contains a character a shell would interpret; percent-encode it {bad_sh}"
            _require(not re.search(r"[\s'\"`$\\]", val), sh_msg)
            if label == "trusted callable project":
                _require("," not in val, f"trusted callable project {val!r} must not contain a comma")
        for val in self.source_ranges:
            _private_network(val, field_name="control-plane source range")

    @classmethod
    def from_fleet_config(cls, config: EyvanFleetConfig, **overrides: tp.Any) -> HeadSpec:
        """Derive a head spec from a fleet configuration and optional CLI overrides."""
        _require(config.provider.type == "gcp", f"eyvan head up supports the gcp provider, not {config.provider.type!r}")
        res = {k: overrides.pop(k, None) or getattr(config.provider, k) for k in ("project", "zone", "region")}
        for k in ("project", "zone"):
            _require(res[k] is not None, f"fleet configuration has no provider.{k} and none was supplied")
        opts = (p.compiled_provider_options.get("bootstrap_egress") for p in config.pools.values())
        decl = {o for o in opts if isinstance(o, str)}
        legal = decl & set(BOOTSTRAP_EGRESS_MODES)
        egress = overrides.pop("egress", None) or (legal.pop() if len(legal) == 1 and len(decl) == 1 else None)
        if not isinstance(egress, str):
            eg_h = "fleet pools declare no single provider_options.bootstrap_egress;"
            raise ValueError(f"{eg_h} pass --egress with one of: {', '.join(BOOTSTRAP_EGRESS_MODES)}")
        rts = (p.get("runtime") for p in config.pool_payloads())
        pys = {py for rt in rts if isinstance(rt, dict) and isinstance(py := rt.get("python"), str) and py}
        overrides["submitter_python"] = overrides.pop("submitter_python", None) or (pys.pop() if len(pys) == 1 else None)
        return cls(fleet=config.name, egress=egress, **res, **{k: v for k, v in overrides.items() if v is not None})

    def as_document(self) -> JsonObject:
        keys = "boot_disk_size_gb egress fleet iap_ssh machine_type network package port project region zone"
        doc = _doc(
            self, keys, external_address=self.has_external_address, resources=dict(sorted(self.resource_names.items()))
        )
        doc |= {"database": "external" if self.database_url else "head-local postgresql"}
        doc |= {
            "provisioning_model": "spot" if self.spot else "standard",
            "trusted_callable_projects": list(self.trusted_callable_projects),
        }
        return {**doc, "team": True} if self.team else doc


@dataclass(frozen=True, slots=True)
class HeadSecrets:
    """Generated credentials required by the control-plane server and cell agent."""

    metrics_token: str
    artifact_token_key: str
    agent_shared_secret: str
    database_password: str
    bootstrap_token: str
    native_worker_root_secret: str

    def __post_init__(self) -> None:
        for item in fields(self):
            val = getattr(self, item.name)
            if item.name == "database_password":
                ok = bool(re.fullmatch(r"[A-Za-z0-9_-]{24,}", val))
                _require(ok, "database_password must be at least 24 URL-safe base64 characters")
            else:
                _require(isinstance(val, str) and len(val) >= 32, f"{item.name} must be at least 32 characters")

    @classmethod
    def generate(cls) -> HeadSecrets:
        """Return fresh high-entropy credentials from the system CSPRNG."""
        import secrets

        return cls(**{f.name: secrets.token_urlsafe(24 if f.name == "database_password" else 32) for f in fields(cls)})

    def __repr__(self) -> str:
        return f"HeadSecrets({', '.join(f'{f.name}=***' for f in fields(self))})"

    def values(self) -> tuple[str, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))

    def database_url(self, spec: HeadSpec) -> str:
        return spec.database_url or f"postgresql+asyncpg://eyvan:{self.database_password}@127.0.0.1:5432/eyvan"

    def environment(
        self,
        spec: HeadSpec,
        *,
        address: str,
        worker_package: WorkerPackage | None = None,
        serves_dashboard: bool = False,
    ) -> dict[str, str]:
        """Return the complete systemd environment mapping for this head."""
        uri = spec.artifact_store_uri
        iss = spec.oidc_issuer
        p = "EYVAN_NATIVE_WORKER_PACKAGE"
        url = f"https://{address}:{spec.port}"
        db = self.database_url(spec)
        base = dict(public_url=url, database_url=db, metrics_token=self.metrics_token)
        env = host_plane_environment(**base, artifact_token_key=self.artifact_token_key, artifact_store_uri=uri)
        trusted = spec.trusted_callable_projects or ((_attr("BOOTSTRAP_CALLABLE_PROJECT"),) if iss is None else ())
        opt: dict[str, str | None] = {
            "EYVAN_AGENT_SHARED_SECRET": self.agent_shared_secret,
            "EYVAN_NATIVE_WORKER_ROOT_SECRET": self.native_worker_root_secret,
            "EYVAN_FLEET_STATE_URI": f"{uri.rstrip('/')}/fleet-state/{spec.fleet}.json" if uri else None,
            "EYVAN_NATIVE_WORKER_ARTIFACT_ROOT_URI": uri,
            "EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP": "1" if spec.allow_insecure_artifact_http else None,
            "EYVAN_DASHBOARD_DIR": HEAD_DASHBOARD_DIR if serves_dashboard else None,
            "EYVAN_OIDC_ISSUER": iss,
            "EYVAN_OIDC_AUDIENCE": spec.oidc_audience if iss is not None else None,
            "EYVAN_BOOTSTRAP_TOKEN": self.bootstrap_token if iss is None else None,
            "EYVAN_TRUSTED_CALLABLE_PROJECTS": ",".join(trusted) if trusted else None,
        }
        if wp := worker_package:
            opt[p] = wp.uri
            opt[f"{p}_SHA256"] = wp.sha256
            opt[f"{p}_GENERATION"] = wp.generation
        env.update((k, v) for k, v in opt.items() if v is not None)
        return env

    def environment_file(self, spec: HeadSpec, **kwargs: tp.Any) -> str:
        return "".join(f"{k}={v}\n" for k, v in sorted(self.environment(spec, **kwargs).items()))


@dataclass(frozen=True, slots=True)
class HeadAction:
    """One planned gcloud invocation."""

    step: HeadStep
    summary: str
    args: tuple[str, ...]
    mutates: bool = False
    sends_stdin: bool = False
    skipped_when_present: bool = False

    def __post_init__(self) -> None:
        _require(bool(self.args), "a head action must carry a concrete command")
        _require(bool(self.summary.strip()), "a head action must carry a summary")

    @property
    def command(self) -> str:
        return shlex.join(("gcloud", *self.args))

    def as_document(self) -> JsonObject:
        keys = "command mutates skipped_when_present summary"
        return _doc(self, keys, step=self.step.value, writes_stdin=self.sends_stdin)


@dataclass(frozen=True, slots=True)
class HeadPlan:
    """Ordered list of actions ``eyvan head up`` would execute."""

    spec: HeadSpec
    actions: tuple[HeadAction, ...]

    @property
    def mutating_actions(self) -> tuple[HeadAction, ...]:
        return tuple(a for a in self.actions if a.mutates)

    def as_document(self) -> JsonObject:
        return {"actions": [a.as_document() for a in self.actions], "dry_run": True, "spec": self.spec.as_document()}

    def render_lines(self) -> tuple[str, ...]:
        s = self.spec
        res_lines = tuple(f"  {k:20} {v}" for k, v in sorted(s.resource_names.items()))
        top = f"eyvan head up would provision {s.instance_name} in {s.project}/{s.zone} and change nothing now."
        acts = [
            line
            for i, a in enumerate(self.actions, start=1)
            for line in (f"  {i:2}. [{'change' if a.mutates else 'read'}] {a.summary}", f"      {a.command}")
        ]
        return (top, "", "Resources:", *res_lines, "", "Actions:", *acts)


@dataclass(frozen=True, slots=True)
class WorkerPackage:
    """Staged native-worker wheel coordinates and integrity metadata."""

    uri: str
    sha256: str
    generation: str


@dataclass(frozen=True, slots=True)
class _LocalWheel:
    data: bytes
    digest: str
    filename: str


def staged_wheel_filename() -> str:
    from eyvan import __version__

    return f"eyvan-{__version__}-py3-none-any.whl"


def eyvan_package_root() -> Path:
    import eyvan

    return Path(eyvan.__file__).resolve().parent


def _local_dashboard_bundle() -> bytes | None:
    import io
    import tarfile

    pkg = Path(eyvan_package_root())
    dist = next((c for c in (pkg.parent / "dashboard/dist", pkg / "_dashboard") if (c / "index.html").is_file()), None)
    if dist is None:
        return None

    def _strip(m: tarfile.TarInfo) -> tarfile.TarInfo:
        m.uid = 0
        m.gid = 0
        m.mtime = 0
        m.uname = ""
        m.gname = ""
        return m

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        archive.add(dist, arcname=".", filter=_strip)
    return buf.getvalue()


def _local_wheel_bytes() -> _LocalWheel:
    import hashlib

    from eyvan.sdk.commands.runtime import native_worker_wheel_builder

    builder = native_worker_wheel_builder()
    try:
        wp = Path(builder.build())
        data = wp.read_bytes()
        return _LocalWheel(data, hashlib.sha256(data).hexdigest(), wp.name)
    finally:
        if callable(close := getattr(builder, "close", None)):
            close()


@dataclass(frozen=True, slots=True)
class HostInstallSpec:
    """Host-local installer parameters shared between ``head up`` and ``team up``."""

    port: int
    install_target: str
    force_reinstall: bool
    local_database: bool = True
    service_user: str = "eyvan-head"
    environment_path: str = HEAD_ENVIRONMENT_PATH
    unit_description: str = "Eyvan control plane head"
    label: str = "head"

    @property
    def venv_python(self) -> str:
        return f"{HEAD_VENV_PATH}/bin/python"


def _systemd_unit(
    desc: str, after: str, user: str, cmd: str, extra: str = "", restart: str = "always", sec: int = 2
) -> str:
    return (
        f"[Unit]\nDescription={desc}\nAfter={after}\nWants=network-online.target\n\n"
        f"[Service]\nType=simple\nUser={user}\n{extra}ExecStart={cmd}\nRestart={restart}\nRestartSec={sec}\n\n"
        "[Install]\nWantedBy=multi-user.target"
    )


def host_tls_lines(*, address_lines: tuple[str, ...], group: str, dns_name: bool = False) -> tuple[str, ...]:
    """Return installer lines that create/preserve a private CA and reissue the server cert as needed."""
    ca = str(_attr("HEAD_CONTROL_PLANE_CA_PATH"))
    chk = f'  || ! openssl x509 -in {HEAD_TLS_CERT_PATH} -noout -checkhost "$head_dns_name" 2>/dev/null'
    name_chk = f"{chk} | grep -q 'does match' \\\n" if dns_name else ""
    san, san_args = ("IP:%s,DNS:%s", '"$head_address" "$head_dns_name"') if dns_name else ("IP:%s", '"$head_address"')
    body = f"""\
install -d -o root -g {group} -m 0750 {HEAD_TLS_DIR}
if [ ! -s {HEAD_TLS_CA_KEY_PATH} ] || [ ! -s {ca} ]; then
  openssl req -x509 -newkey rsa:3072 -nodes -days 3650 -subj '/CN=Eyvan control-plane head CA' \
-keyout {HEAD_TLS_CA_KEY_PATH} -out {ca} \
-addext 'basicConstraints=critical,CA:TRUE' -addext 'keyUsage=critical,keyCertSign,cRLSign'
fi
chown root:root {HEAD_TLS_CA_KEY_PATH}
chmod 0600 {HEAD_TLS_CA_KEY_PATH}
chmod 0644 {ca}
if ! openssl x509 -in {HEAD_TLS_CERT_PATH} -noout -checkip "$head_address" 2>/dev/null | grep -q 'does match' \\
{name_chk}  || ! openssl verify -CAfile {ca} {HEAD_TLS_CERT_PATH} >/dev/null 2>&1 \\
  || ! openssl x509 -in {HEAD_TLS_CERT_PATH} -noout -checkend 2592000 >/dev/null 2>&1; then
  openssl req -new -newkey rsa:3072 -nodes -subj "/CN=$head_address" -keyout {HEAD_TLS_KEY_PATH} \
-out {HEAD_TLS_DIR}/server.csr
  openssl x509 -req -in {HEAD_TLS_DIR}/server.csr -CA {ca} -CAkey {HEAD_TLS_CA_KEY_PATH} \
-CAcreateserial -CAserial {HEAD_TLS_DIR}/ca.srl -days 825 -out {HEAD_TLS_CERT_PATH} \
-extfile <(printf 'subjectAltName={san}\\nbasicConstraints=CA:FALSE\\n\
keyUsage=digitalSignature,keyEncipherment\\nextendedKeyUsage=serverAuth\\n' {san_args})
  rm -f {HEAD_TLS_DIR}/server.csr
fi
chown root:{group} {HEAD_TLS_KEY_PATH} {HEAD_TLS_CERT_PATH}
chmod 0640 {HEAD_TLS_KEY_PATH}
chmod 0644 {HEAD_TLS_CERT_PATH}
"""
    return ("", *address_lines, *body.split("\n"))


def host_prelude_lines(host: HostInstallSpec) -> tuple[str, ...]:
    """Return script prelude, apt helper, env-file check, and system service user setup."""
    u = host.service_user
    return tuple(
        f"""\
#!/bin/bash
set -euo pipefail
umask 022
export DEBIAN_FRONTEND=noninteractive
eyvan_apt_get() {{
  if ! command -v apt-get >/dev/null 2>&1; then
    echo 'the Eyvan {host.label} installer requires apt-get' >&2
    return 127
  fi
  command apt-get -o DPkg::Lock::Timeout=300 "$@"
}}

if [ ! -r {host.environment_path} ]; then
  echo 'the Eyvan {host.label} environment {host.environment_path} is missing' >&2
  exit 1
fi

if ! getent group {u} >/dev/null 2>&1; then
  groupadd --system {u}
fi
if ! id -u {u} >/dev/null 2>&1; then
  useradd --system --gid {u} --home-dir /var/lib/eyvan --create-home --shell /usr/sbin/nologin {u}
fi
install -d -o {u} -g {u} -m 0750 /var/lib/eyvan""".split("\n")
    )


def host_server_unit(host: HostInstallSpec) -> str:
    """Return the systemd unit running ``eyvan-server``."""
    after = "network-online.target postgresql.service" if host.local_database else "network-online.target"
    cmd = f"{HEAD_VENV_PATH}/bin/eyvan-server --host 0.0.0.0 --port {host.port}"
    u = host.service_user
    extra = f"Group={u}\nEnvironmentFile={host.environment_path}\nEnvironment=PYTHONUNBUFFERED=1\n"
    return _systemd_unit(host.unit_description, after, u, cmd, extra)


def host_venv_lines(host: HostInstallSpec) -> tuple[str, ...]:
    """Return installer lines that create the venv, install Eyvan, and symlink the CLI."""
    py = host.venv_python
    target = host.install_target
    pip_re = f"\n{py} -m pip install --disable-pip-version-check --force-reinstall --no-deps {target}"
    forced = pip_re if host.force_reinstall else ""
    return tuple(
        f"""\
# The virtual environment, built with the interpreter the image ships.
# `uv` is deliberately not required: a missing uv is one of the failures
# this command exists to remove, and python3-venv is in the base image or
# one apt-get away.
if ! {py} -m pip --version >/dev/null 2>&1; then
  if ! python3 -m ensurepip --version >/dev/null 2>&1; then
    eyvan_apt_get update
    eyvan_apt_get install -y --no-install-recommends python3-venv
  fi
  rm -rf {HEAD_VENV_PATH}
  install -d -m 0755 /opt/eyvan
  python3 -m venv {HEAD_VENV_PATH}
fi
{py} -m pip install --disable-pip-version-check --upgrade {target}{forced}
chmod -R a+rX {HEAD_VENV_PATH}

# Put the CLI on PATH. A head that has just told an operator to run
# `eyvan up <fleet.yaml>` and then answers `command not found` has
# undone its own instruction, and the venv path is not something anyone
# should have to be told. An existing regular file is left alone: it is
# somebody else's install, and this script owns /opt, not /usr/local.
install -d -m 0755 /usr/local/bin
if [ ! -e /usr/local/bin/eyvan ] || [ -L /usr/local/bin/eyvan ]; then
  ln -sfn {HEAD_VENV_PATH}/bin/eyvan /usr/local/bin/eyvan
else
  echo 'eyvan: /usr/local/bin/eyvan is not a symlink; leaving it as it is' >&2
fi
""".split("\n")
    )


def host_postgres_lines(host: HostInstallSpec) -> tuple[str, ...]:
    """Return installer lines that provision local PostgreSQL and the ``eyvan`` role/db."""
    return tuple(
        f"""\
# A head-local PostgreSQL: the control plane refuses a network bind on
# any other backend, and asking an operator to bring a database before
# they have a head is how a one-command install becomes fifteen.
if ! command -v psql >/dev/null 2>&1; then
  eyvan_apt_get update
  eyvan_apt_get install -y --no-install-recommends postgresql
fi
systemctl enable --now postgresql
# Read straight out of the environment file rather than sourcing it:
# sourcing runs an operator-supplied URL through the shell, and a
# database password is exactly the string that should never be parsed.
eyvan_database_password=$(
  {host.venv_python} - {host.environment_path} <<'EYVAN_HEAD_PASSWORD'
import sys
import urllib.parse

url = ""
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        key, separator, value = line.partition("=")
        if separator and key.strip() == "EYVAN_DATABASE_URL":
            url = value.strip()
print(urllib.parse.unquote(urllib.parse.urlsplit(url).password or ""))
EYVAN_HEAD_PASSWORD
)
if [ -z "${{eyvan_database_password}}" ]; then
  echo 'the {host.label} database URL carries no password' >&2
  exit 1
fi
# Delivered on stdin: a password in psql's argv is readable in ps.
runuser -u postgres -- psql -v ON_ERROR_STOP=1 -f - <<EYVAN_HEAD_ROLE
DO \\$\\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'eyvan') THEN
    CREATE ROLE eyvan LOGIN PASSWORD '${{eyvan_database_password}}';
  ELSE
    ALTER ROLE eyvan LOGIN PASSWORD '${{eyvan_database_password}}';
  END IF;
END
\\$\\$;
EYVAN_HEAD_ROLE
if ! runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_database WHERE datname = 'eyvan'" | grep -q 1; then
  runuser -u postgres -- createdb --owner eyvan eyvan
fi
""".split("\n")
    )


def host_plane_environment(**kw: str | None) -> dict[str, str]:
    """Return the infrastructure environment for a single-host plane without mode flags."""
    env = {
        "EYVAN_ARTIFACT_TOKEN_KEY": str(kw["artifact_token_key"]),
        _attr("CONTROL_PLANE_CA_FILE_ENV"): str(_attr("HEAD_CONTROL_PLANE_CA_PATH")),
        "EYVAN_DATABASE_URL": str(kw["database_url"]),
        "EYVAN_METRICS_TOKEN": str(kw["metrics_token"]),
        "EYVAN_PUBLIC_URL": str(kw["public_url"]),
        "EYVAN_REPOSITORY_BACKEND": "postgres",
        "EYVAN_TLS_CERT_FILE": HEAD_TLS_CERT_PATH,
        "EYVAN_TLS_KEY_FILE": HEAD_TLS_KEY_PATH,
    }
    return {**env, "EYVAN_ARTIFACT_STORE_URI": uri} if (uri := kw.get("artifact_store_uri")) is not None else env


def render_head_bootstrap_script(spec: HeadSpec) -> str:
    """Render the credential-free idempotent bootstrap script run under ``sudo`` on the head."""
    _require(bool(spec.package.strip()), "head package specification must be non-empty")
    host = spec.host_install_spec()
    team_line = "team: true\n" if spec.team else ""
    addr = tuple(
        f"""\
# TLS for the control-plane listener, under a CA this head owns.
head_address=$(sed -n 's#^EYVAN_PUBLIC_URL=https://\\([^:/]*\\):.*#\\1#p' {HEAD_ENVIRONMENT_PATH})
if [ -z "$head_address" ]; then
  echo 'EYVAN_PUBLIC_URL in {HEAD_ENVIRONMENT_PATH} must be https://ADDRESS:PORT' >&2
  exit 1
fi""".split("\n")
    )
    submitter = (
        f"""\
# An interpreter matching the one this fleet's workers run.
#
# A serialized callable cannot load on any other version, so a head
# whose Python differs from its workers' can submit nothing at all:
# every rank dies on the version check *after* the accelerator has
# been provisioned. Observed on a live multislice v5p-16 -- two slices
# built, four ranks started, all four dead on 'callable requires
# Python 3.12; current runtime is 3.10'.
#
# uv is used only here, and only to fetch a standalone interpreter the
# base image does not carry. The head's own venv is still built with
# the image's python3, so a uv that cannot be fetched costs the
# submitter environment and nothing else.
#
# Every step is inside the `if`, because this script runs under
# `set -e`: a failed interpreter download would otherwise abort the
# bootstrap before PostgreSQL and the unit, turning a convenience
# into a head that does not come up at all. A partial venv is
# removed rather than left, because the command this prints names
# that path -- and a broken interpreter there is worse than none.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin sh || true
fi
#
# The interpreter is installed under /opt rather than root's home.
# uv's default is ~/.local/share/uv/python, and this script runs as
# root: the venv's `python` is a symlink into a 0700 directory, so
# every operator who is not root gets `Permission denied` from the
# path this head just told them to use. Found by running it.
if command -v uv >/dev/null 2>&1 && \\
   rm -rf {HEAD_SUBMITTER_DIR} && \\
   export UV_PYTHON_INSTALL_DIR={HEAD_PYTHON_DIR} && \\
   install -d -m 0755 {HEAD_PYTHON_DIR} && \\
   uv venv --python {shlex.quote(spec.submitter_python)} {HEAD_SUBMITTER_DIR} && \\
   uv pip install --python {HEAD_SUBMITTER_DIR}/bin/python --quiet {HEAD_WHEEL_DIR}/*.whl && \\
   chmod -R a+rX {HEAD_PYTHON_DIR} {HEAD_SUBMITTER_DIR}; then
  echo 'eyvan: submitter interpreter ready at {HEAD_SUBMITTER_DIR}/bin/python'
else
  rm -rf {HEAD_SUBMITTER_DIR}
  echo 'eyvan: no Python {spec.submitter_python} submitter was installed; this head still serves,
   but @execute run on it will refuse to submit' >&2
fi
""".split("\n")
        if spec.submitter_python
        else ()
    )
    agent_cmd = f"{HEAD_VENV_PATH}/bin/eyvan-agent --host 0.0.0.0 --port {HEAD_AGENT_PORT}"
    env_f = f"EnvironmentFile={HEAD_ENVIRONMENT_PATH}\n"
    a_desc = "Eyvan cell agent on the control-plane head"
    a_after = f"network-online.target {HEAD_SERVICE_NAME}"
    agent_unit = _systemd_unit(a_desc, a_after, "eyvan-head", agent_cmd, env_f, "on-failure", 3)
    node_py = (
        "from eyvan.sdk.node import HEAD_ENVIRONMENT_PATH, NODE_CONTEXT_PATH, write_node_context; "
        f"write_node_context(HEAD_ENVIRONMENT_PATH, NODE_CONTEXT_PATH, fleet={spec.fleet!r})"
    )
    group_block = """\
# Group membership rather than a copy of the credential. Anyone who can
# reach this host over IAP already has sudo and can already read this
# file -- which is exactly what `head up` used to tell them to do. This
# removes the sudo round trip and grants no authority they lacked. It
# takes effect at their next login, which is why the SDK names the group
# when the read is refused.
if [ -n "${SUDO_USER:-}" ]; then usermod -aG eyvan-head "${SUDO_USER}"; fi
"""
    tail = f"""\
cat >/etc/systemd/system/{HEAD_SERVICE_NAME} <<'EYVAN_HEAD_UNIT'
{host_server_unit(host)}
EYVAN_HEAD_UNIT
chmod 0644 /etc/systemd/system/{HEAD_SERVICE_NAME}
cat >/etc/systemd/system/{HEAD_AGENT_SERVICE_NAME} <<'EYVAN_AGENT_UNIT'
{agent_unit}
EYVAN_AGENT_UNIT
chmod 0644 /etc/systemd/system/{HEAD_AGENT_SERVICE_NAME}
cat >{PLATFORM_CONFIG_PATH} <<'EYVAN_PLATFORM'
version: 1
{team_line}agents:
  default:
    endpoint: http://127.0.0.1:{HEAD_AGENT_PORT}
EYVAN_PLATFORM
chmod 0644 {PLATFORM_CONFIG_PATH}
{host.venv_python} -c {shlex.quote(node_py)}
systemctl daemon-reload
systemctl enable {HEAD_AGENT_SERVICE_NAME}
systemctl restart {HEAD_AGENT_SERVICE_NAME}
"""
    env_p = HEAD_ENVIRONMENT_PATH
    tls = host_tls_lines(address_lines=addr, group="eyvan-head")
    pg = host_postgres_lines(host) if host.local_database else ()
    head_lines = (*host_prelude_lines(host), f"chown root:eyvan-head {env_p}", f"chmod 0640 {env_p}", *tls)
    return "\n".join((*head_lines, *group_block.split("\n"), *host_venv_lines(host), *submitter, *pg, *tail.split("\n")))


@dataclass(frozen=True, slots=True)
class HeadUpResult:
    """Non-secret summary of one ``eyvan head up`` run."""

    spec: HeadSpec
    address: str
    adopted_instance: bool
    created_firewall_rules: tuple[str, ...]
    source_ranges: tuple[str, ...]
    wrote_environment: bool
    service_state: str
    serves_dashboard: bool = False

    @property
    def dashboard_url(self) -> str | None:
        return self.url if self.serves_dashboard else None

    @property
    def url(self) -> str:
        return f"https://{self.address}:{self.spec.port}"

    @property
    def next_command(self) -> str:
        submit = f"{HEAD_SUBMITTER_DIR}/bin/python train.py" if self.spec.submitter_python else "python train.py"
        ca_env = _attr("CONTROL_PLANE_CA_FILE_ENV")
        ca_path = _attr("HEAD_CONTROL_PLANE_CA_PATH")
        return (
            f"on the head: eyvan up <fleet.yaml> && {submit}   |   "
            f"elsewhere: {ca_env}=<copy of {ca_path}> eyvan --url {self.url} --token <token> up <fleet.yaml>"
        )

    @property
    def dashboard_note(self) -> str | None:
        if self.dashboard_url is None:
            return None
        s = self.spec
        return (
            f"Operations UI: open {self.url} in a browser. From outside the VPC, forward it first: "
            f"gcloud compute start-iap-tunnel {s.instance_name} {s.port} "
            f"--local-host-port=localhost:{s.port} --zone {s.zone} --project {s.project}"
        )

    @property
    def authentication_warning(self) -> str | None:
        if self.spec.oidc_issuer is not None:
            return None
        ca_env = _attr("CONTROL_PLANE_CA_FILE_ENV")
        ca_path = _attr("HEAD_CONTROL_PLANE_CA_PATH")
        return (
            "This head has no EYVAN_OIDC_ISSUER, so it authenticates with a generated bootstrap token instead. "
            "On the head itself nothing needs configuring: the CLI and the Python SDK discover this plane's "
            "address and credential from the node. From anywhere else, read it with "
            "`sudo grep EYVAN_BOOTSTRAP_TOKEN /etc/eyvan/head.env` and pass `eyvan --token <token> --url <address>`,"
            f" with {ca_env} naming a copy of {ca_path}: the head serves HTTPS under a CA it generated for itself. "
            "Register an identity provider and re-run with --oidc-issuer to retire it."
        )

    @property
    def artifact_store_warning(self) -> str | None:
        if self.spec.artifact_store_uri is not None:
            return None
        return (
            "This head has no --artifact-store-uri, so it published no native-worker wheel and named no shared "
            "fleet-state document. Every eyvan-native capacity request will be refused with "
            "'requires EYVAN_NATIVE_WORKER_PACKAGE', on the first submission rather than now. Re-run with "
            "`eyvan head up --artifact-store-uri gs://<bucket>/<prefix>`."
        )

    @property
    def wheelhouse_warning(self) -> str | None:
        if self.spec.egress != "private-google-access":
            return None
        return (
            "This head selected --egress private-google-access, whose workers cannot reach PyPI. It publishes the "
            "native-worker wheel but not a wheelhouse of its dependencies, so every eyvan-native TPU request will "
            "be refused with 'requires EYVAN_NATIVE_WORKER_WHEELHOUSE' -- on the first request rather than now. "
            "Stage one and set EYVAN_NATIVE_WORKER_WHEELHOUSE in /etc/eyvan/head.env, or use --egress cloud-nat."
        )

    @property
    def callable_trust_warning(self) -> str | None:
        if self.spec.trusted_callable_projects or self.spec.oidc_issuer is None:
            return None
        return (
            "This head trusts no project for callable workloads, so every @execute submission is refused with "
            "403 after authenticating; command workloads are unaffected. Re-run with "
            "`eyvan head up --trust-callable-project <org>/<project>` to grant it."
        )

    def as_document(self) -> JsonObject:
        k1 = "address adopted_instance authentication_warning artifact_store_warning wheelhouse_warning "
        k2 = "callable_trust_warning dashboard_url next_command service_state url wrote_environment"
        sub = f"{HEAD_SUBMITTER_DIR}/bin/python" if self.spec.submitter_python else None
        d = _doc(self, k1 + k2, submitter_python_path=sub, node_context_path=str(_attr("NODE_CONTEXT_PATH")))
        d.update(created_firewall_rules=list(self.created_firewall_rules), instance=self.spec.instance_name)
        return {**d, "source_ranges": list(self.source_ranges), "spec": self.spec.as_document()}


@dataclass(frozen=True, slots=True)
class HeadStatusResult:
    """Observed instance, ingress, and systemd unit state for a head."""

    spec: HeadSpec
    exists: bool
    instance_status: str | None
    address: str | None
    source_ranges: tuple[str, ...]
    service_state: str | None

    def as_document(self) -> JsonObject:
        s = self.spec
        url = None if self.address is None else f"https://{self.address}:{self.spec.port}"
        base = _doc(self, "address exists instance_status service_state", instance=s.instance_name, url=url)
        return {**base, **_doc(s, "port project zone", source_ranges=list(self.source_ranges))}


@dataclass(frozen=True, slots=True)
class HeadDownResult:
    """Summary of one confirmed head teardown."""

    spec: HeadSpec
    deleted_instance: bool
    deleted_firewall_rules: tuple[str, ...]

    def as_document(self) -> JsonObject:
        s = self.spec
        extra = dict(deleted_firewall_rules=list(self.deleted_firewall_rules), instance=s.instance_name)
        return {**_doc(self, "deleted_instance", **extra), **_doc(s, "project zone")}


class HeadProvisioner:
    """Provision, inspect, roll back, and tear down one Eyvan control-plane head."""

    def __init__(
        self,
        spec: HeadSpec,
        *,
        runner: HeadCommandRunner | None = None,
        command_timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S,
        secret_factory: tp.Callable[[], HeadSecrets] | None = None,
        ssh_ready_attempts: int = DEFAULT_SSH_READY_ATTEMPTS,
        ssh_ready_delay_s: float = DEFAULT_SSH_READY_DELAY_S,
        sleep: tp.Callable[[float], None] | None = None,
        wheel_source: tp.Callable[[], _LocalWheel] | None = None,
        dashboard_source: tp.Callable[[], bytes | None] | None = None,
    ):
        _check_num(command_timeout_s, "command_timeout_s must be a positive number", strict=True)
        _check_num(ssh_ready_attempts, "ssh_ready_attempts must be a positive integer", integer=True, lo=1)
        _check_num(ssh_ready_delay_s, "ssh_ready_delay_s must be a non-negative number")
        self.spec = spec
        self.ssh_ready_attempts = ssh_ready_attempts
        self.ssh_ready_delay_s = float(ssh_ready_delay_s)
        self.command_timeout_s = float(command_timeout_s)
        self._sleep = sleep or time.sleep
        self._wheel_source = wheel_source
        self._dashboard_source = dashboard_source
        self._runner = runner or _run_gcloud
        self._secret_factory = secret_factory or HeadSecrets.generate

    def plan(self) -> HeadPlan:
        """Return every action ``up`` would execute, without issuing any command."""
        spec = self.spec
        ranges = self.spec.source_ranges or None
        actions = [self._act("instance_lookup"), self._act("instance_create"), self._act("address")]
        if ranges is None:
            actions.append(self._act("subnet_lookup"))
        for rule in self._firewall_rules(ranges):
            actions.extend((self._act("fw_lookup", rule[0]), self._firewall_create(rule)))
        actions.append(self._act("env_lookup"))
        if spec.artifact_store_uri is not None:
            stub = _LocalWheel(b"", "<sha256-of-this-distribution>", staged_wheel_filename())
            actions.extend(self._worker_pkg_actions(stub))
        if (self._dashboard_source or _local_dashboard_bundle)() is not None:
            actions.append(self._act("stage_dashboard"))
        actions.append(self._act("configure"))
        if spec.stages_wheel:
            actions.append(self._stage_wheel_action())
        return HeadPlan(spec, (*actions, *self._tail_actions(), self._service_settled_action()))

    def up(self, *, rotate_secrets: bool = False) -> HeadUpResult:
        """Create or adopt one head and leave its control plane running."""
        import base64
        import ipaddress
        import tempfile

        spec = self.spec
        existing = self._describe_instance()
        if existing is None:
            self._run(self._act("instance_create"))
        addr_act = self._act("address")
        raw_addr = self._run(addr_act).stdout.strip()
        st_a = addr_act.step
        try:
            ip = ipaddress.ip_address(raw_addr)
        except ValueError as exc:
            raise HeadCommandError(st_a, f"gcloud returned {raw_addr!r} instead of an internal address") from exc
        if not isinstance(ip, ipaddress.IPv4Address) or not ip.is_private:
            raise HeadCommandError(st_a, f"head address {raw_addr!r} is not an internal VPC IPv4 address")
        address = str(ip)
        if not (ranges := spec.source_ranges):
            sub_act = self._act("subnet_lookup")
            ranges = tuple(ln.strip() for ln in self._run(sub_act).stdout.splitlines() if ln.strip())
            if not ranges:
                p1 = f"network {spec.network} has no subnet in {spec.region}, so Eyvan cannot restrict"
                raise HeadIngressError(
                    sub_act.step,
                    f"{p1} control-plane ingress to internal ranges; create the subnet or pass --source-range",
                )
            s1 = "; Eyvan refuses to open the control-plane port to it."
            sfx = f"{s1} Pass explicit internal --source-range values instead"
            self._check_ingress(ranges, sub_act.step, "discovered subnet range", sfx, allow_iap=False)
        created: list[str] = []
        for rule in self._firewall_rules(ranges):
            if (ex_fw := self._describe_firewall(rule[0])) is not None:
                sfx = "; Eyvan will not run a control plane behind it. Narrow or delete the rule"
                fld = f"firewall rule {rule[0]} source range"
                self._check_ingress(_source_ranges(ex_fw), HeadStep.FIREWALL_LOOKUP, fld, sfx)
            else:
                self._check_ingress(rule[2], HeadStep.FIREWALL_CREATE, "control-plane source range")
                self._run(self._firewall_create(rule))
                created.append(rule[0])
        write_env = rotate_secrets
        if not write_env:
            env_act = self._act("env_lookup")
            for attempt in range(1, self.ssh_ready_attempts + 1):
                env_res = self._run(env_act, check=False)
                if env_res.returncode == 0:
                    break
                if attempt == self.ssh_ready_attempts:
                    el = self.ssh_ready_delay_s * (attempt - 1)
                    err = f"{_diagnostic(env_act, env_res)} (after {attempt} attempts over {el:g}s)"
                    raise HeadCommandError(env_act.step, err)
                self._sleep(self.ssh_ready_delay_s)
            if (out := env_res.stdout.strip()).endswith((_ENV_PRESENT, _ENV_ABSENT)):
                write_env = out.endswith(_ENV_ABSENT)
            else:
                err = f"the head answered {out!r} instead of a credential-presence marker"
                raise HeadCommandError(env_act.step, err)
        wheel = (self._wheel_source or _local_wheel_bytes)() if (spec.stages_wheel or write_env) else None
        wp: WorkerPackage | None = None
        if wheel is not None and spec.artifact_store_uri is not None:
            upload, generation = self._worker_pkg_actions(wheel)
            with tempfile.TemporaryDirectory(prefix="eyvan-worker-wheel-") as directory:
                src = Path(directory) / wheel.filename
                src.write_bytes(wheel.data)
                self._run(replace(upload, args=tuple(str(src) if p is _WHEEL_PLACEHOLDER else p for p in upload.args)))
            if not (staged := self._run(generation).stdout.strip()).isdigit():
                p1 = f"GCS reported {staged!r} as the generation of the staged worker wheel; a positive integer is"
                p2 = "required, because it is what pins the package URI to the exact bytes a worker will verify"
                raise HeadCommandError(HeadStep.WORKER_PACKAGE_GENERATION, f"{p1} {p2}")
            wp = WorkerPackage(generation.args[3], wheel.digest, staged)
        if (dash := (self._dashboard_source or _local_dashboard_bundle)()) is not None:
            self._run(self._act("stage_dashboard"), stdin_text=base64.b64encode(dash).decode())
        if write_env:
            sf = self._secret_factory()
            env = sf.environment_file(spec, address=address, worker_package=wp, serves_dashboard=dash is not None)
            self._run(self._act("configure"), stdin_text=env)
        elif wp is not None:
            p = "EYVAN_NATIVE_WORKER_PACKAGE"
            ep = HEAD_ENVIRONMENT_PATH
            kv = f"{p}={wp.uri}\n{p}_SHA256={wp.sha256}\n{p}_GENERATION={wp.generation}"
            msg = "point this head's environment at the worker wheel just published"
            cmd = f"sed -i '/^{p}/d' {ep}; printf '%s\\n' {shlex.quote(kv)} >> {ep}"
            self._run(self._sh(HeadStep.STAGE_WORKER_PACKAGE, msg, cmd, m=True))
        if spec.stages_wheel:
            assert wheel is not None
            b64 = base64.b64encode(wheel.data).decode()
            self._verify_staged_wheel(
                sent=wheel.digest, observed=self._run(self._stage_wheel_action(), stdin_text=b64).stdout.strip()
            )
        tails = (render_head_bootstrap_script(spec), None, None, None)
        for act, payload in zip(self._tail_actions(), tails, strict=True):
            self._run(act, stdin_text=payload)
        svc_act = self._service_settled_action()
        svc = HEAD_SERVICE_NAME
        res = self._run(svc_act, check=False)
        st = res.stdout.strip() or "unknown"
        if res.returncode != 0 or st != "active":
            jcmd = f"gcloud compute ssh {spec.instance_name} --zone {spec.zone}"
            err = f"{svc} is {st}, not active; read its output with `{jcmd} --command 'sudo journalctl -u {svc} -n 100'`"
            raise HeadCommandError(svc_act.step, err)
        ad = existing is not None
        hd = dash is not None
        return HeadUpResult(spec, address, ad, tuple(created), tuple(ranges), write_env, st, hd)

    def status(self) -> HeadStatusResult:
        """Report the head's instance, ingress, and systemd unit state."""
        spec = self.spec
        if (inst := self._describe_instance()) is None:
            return HeadStatusResult(spec, False, None, None, (), None)
        st = inst.get("status")
        rule = self._describe_firewall(spec.firewall_rule_name)
        msg = f"report {HEAD_SERVICE_NAME}'s state"
        cmd = f"sudo systemctl is-active {HEAD_SERVICE_NAME}"
        act = self._ssh_action(HeadStep.SERVICE_VERIFY, msg, cmd)
        svc = (self._run(act, check=False).stdout.strip() or "unknown") if st == "RUNNING" else None
        status = st if isinstance(st, str) else None
        return HeadStatusResult(spec, True, status, _internal_address(inst), _source_ranges(rule), svc)

    def rollback(self, *, confirmed: bool) -> str:
        """Reinstall the previously superseded wheel and restart both head systemd units."""
        pdir = HEAD_PREVIOUS_WHEEL_DIR
        svc = HEAD_SERVICE_NAME
        ag = HEAD_AGENT_SERVICE_NAME
        if not confirmed:
            raise HeadError(
                HeadStep.INSTALL, "rolling back replaces the running control-plane build; pass --yes to confirm"
            )
        if self._describe_instance() is None:
            raise HeadError(HeadStep.INSTALL, f"no head named {self.spec.instance_name} to roll back")
        p_msg = f"find the newest superseded wheel in {pdir}"
        p_cmd = f"ls -1t {pdir}/*.whl 2>/dev/null | head -1"
        if not (previous := self._run(self._sh(HeadStep.INSTALL, p_msg, p_cmd), check=False).stdout.strip()):
            err = f"no superseded wheel is retained in {pdir}; a head keeps one only after it"
            raise HeadError(HeadStep.INSTALL, f"{err} has been upgraded at least once since retention was added")
        id_py = "from eyvan._internal.build_identity import build_identity; print(build_identity().source_digest or '')"
        build_cmd = f"sudo {HEAD_VENV_PATH}/bin/python -c {shlex.quote(id_py)}"
        build_act = self._ssh_action(HeadStep.SERVICE_VERIFY, "report the head's running build digest", build_cmd)
        before = self._run(build_act, check=False).stdout.strip()
        pip_base = f"{HEAD_VENV_PATH}/bin/python -m pip install --disable-pip-version-check --force-reinstall --no-deps"
        self._run(self._sh(HeadStep.INSTALL, f"reinstall {previous}", f"{pip_base} {shlex.quote(previous)}"))
        self._run(
            self._ssh_action(HeadStep.SERVICE_START, f"restart {svc} and {ag}", f"sudo systemctl restart {svc} {ag}")
        )
        if (after := self._run(build_act, check=False).stdout.strip()) == before:
            hdr = f"the head still reports build {after or 'unknown'} after reinstalling {previous}"
            tail = "the rollback did not take, so the units are running the build you tried to leave"
            raise HeadError(HeadStep.SERVICE_VERIFY, f"{hdr}; {tail}")
        return after

    def down(self, *, confirmed: bool) -> HeadDownResult:
        """Delete an Eyvan-owned head VM and its managed firewall rules."""
        s = self.spec
        if not confirmed:
            msg = "tearing down a control plane destroys its durable state; pass --yes to confirm"
            raise HeadError(HeadStep.INSTANCE_DELETE, msg)
        deleted_vm = False
        deleted_rules = []
        if self._describe_instance() is not None:
            msg = f"delete head {s.instance_name} and its boot disk"
            self._run(
                self._g(HeadStep.INSTANCE_DELETE, msg, f"instances delete {s.instance_name} --quiet", z=True, m=True)
            )
            deleted_vm = True
        for rule in self._firewall_rules(None):
            if self._describe_firewall(rule[0]) is not None:
                msg = f"delete Eyvan-owned firewall rule {rule[0]}"
                self._run(self._g(HeadStep.FIREWALL_DELETE, msg, f"firewall-rules delete {rule[0]} --quiet", m=True))
                deleted_rules.append(rule[0])
        return HeadDownResult(s, deleted_vm, tuple(deleted_rules))

    # -- action builders --------------------------------------------------

    def _g(
        self, step: HeadStep, summary: str, cmd: str, *extra: str, z: bool = False, m: bool = False, sk: bool = False
    ) -> HeadAction:
        zone = ("--zone", self.spec.zone) if z else ()
        args = ("compute", *cmd.split(), "--project", self.spec.project, *zone, *extra)
        return HeadAction(step, summary, args, m, False, sk)

    def _ssh_action(
        self, step: HeadStep, summary: str, remote_command: str, *, mutates: bool = False, **kw: bool
    ) -> HeadAction:
        s = self.spec
        tr = "--tunnel-through-iap" if self.spec.iap_ssh else "--internal-ip"
        base = ("compute", "ssh", s.instance_name, "--project", s.project, "--zone", s.zone)
        args = (*base, tr, "--quiet", "--command", remote_command)
        st = kw.get("sends_stdin", False)
        sk = kw.get("skipped_when_present", False)
        return HeadAction(step, summary, args, mutates, st, sk)

    def _sh(self, step: HeadStep, summary: str, script: str, *, m: bool = False, s: bool = False) -> HeadAction:
        return self._ssh_action(step, summary, "sudo /bin/sh -ec " + shlex.quote(script), mutates=m, sends_stdin=s)

    def _act(self, kind: str, name: str = "") -> HeadAction:
        s = self.spec
        if kind == "fw_lookup":
            msg = f"look up firewall rule {name} and require Eyvan's ownership description"
            return self._g(HeadStep.FIREWALL_LOOKUP, msg, f"firewall-rules describe {name} --format=json")
        if kind == "instance_lookup":
            msg = f"look up {s.instance_name} and require Eyvan's ownership label before adopting it"
            return self._g(HeadStep.INSTANCE_LOOKUP, msg, f"instances describe {s.instance_name} --format=json", z=True)
        if kind == "instance_create":
            labels = ",".join(f"{k}={v}" for k, v in sorted(s.labels.items()))
            extra = (
                f"--machine-type {s.machine_type} --image-family {s.image_family} --image-project {s.image_project} "
                f"--boot-disk-size {s.boot_disk_size_gb}GB --boot-disk-type pd-balanced --network {s.network} "
                f"--labels {labels} --tags {s.network_tag} --scopes https://www.googleapis.com/auth/cloud-platform"
            ).split()
            for f, v in (("--subnet", s.subnetwork), ("--service-account", s.service_account)):
                if v:
                    extra += [f, v]
            extra += [] if s.has_external_address else ["--no-address"]
            extra += ["--provisioning-model=SPOT", "--instance-termination-action=STOP"] if s.spot else []
            lbl = f"{HEAD_MANAGED_LABEL_KEY}={HEAD_MANAGED_LABEL_VALUE}"
            msg = f"create {s.machine_type} head {s.instance_name} labelled {lbl}"
            c = f"instances create {s.instance_name}"
            return self._g(HeadStep.INSTANCE_CREATE, msg, c, *extra, "--quiet", z=True, m=True, sk=True)
        if kind == "address":
            cmd = f"instances describe {s.instance_name} --format=value(networkInterfaces[0].networkIP)"
            return self._g(HeadStep.INSTANCE_ADDRESS, f"read {s.instance_name}'s internal VPC address", cmd, z=True)
        if kind == "subnet_lookup":
            p1 = f"list internal subnet ranges of network {s.network} in {s.region};"
            cmd = f"networks subnets list --network={s.network} --regions={s.region} --format=value(ipCidrRange)"
            return self._g(
                HeadStep.SUBNET_LOOKUP, f"{p1} a range that is not RFC 1918 is refused rather than opened", cmd
            )
        if kind == "env_lookup":
            cmd = f"if [ -f {HEAD_ENVIRONMENT_PATH} ]; then echo {_ENV_PRESENT}; else echo {_ENV_ABSENT}; fi"
            return self._sh(HeadStep.SECRET_LOOKUP, "check whether this head already holds generated credentials", cmd)
        if kind == "stage_dashboard":
            d = HEAD_DASHBOARD_DIR
            c1 = f"rm -rf {d}; install -d -m 0755 {d}; base64 -d | tar -xzf - -C {d};"
            cmd = f"{c1} chmod -R a+rX {d}; test -f {d}/index.html && echo staged"
            return self._sh(HeadStep.STAGE_DASHBOARD, f"stage the operations dashboard into {d}", cmd, m=True, s=True)
        m1 = "generate EYVAN_METRICS_TOKEN, EYVAN_ARTIFACT_TOKEN_KEY and EYVAN_AGENT_SHARED_SECRET"
        msg = f"{m1} and install them as {HEAD_ENVIRONMENT_PATH} (mode 0600, delivered on stdin)"
        cmd = f"sudo install -D -m 0600 -o root -g root /dev/stdin {HEAD_ENVIRONMENT_PATH}"
        return self._ssh_action(HeadStep.CONFIGURE, msg, cmd, mutates=True, sends_stdin=True, skipped_when_present=True)

    def _firewall_rules(self, ranges: tp.Sequence[str] | None) -> tuple[tuple[str, int, tuple[str, ...], str], ...]:
        s = self.spec
        base = (s.firewall_rule_name, s.port, tuple(ranges or (UNRESOLVED_SOURCE_RANGES,)), "control-plane API")
        ssh = (s.ssh_firewall_rule_name, 22, (IAP_TCP_FORWARDING_RANGE,), "IAP TCP forwarding for SSH")
        return (base, ssh) if s.iap_ssh else (base,)

    def _firewall_create(self, rule: tuple[str, int, tuple[str, ...], str]) -> HeadAction:
        name, port, ranges, purpose = rule
        s = self.spec
        flags = (
            f"--network {s.network} --direction=INGRESS --priority=1000 --allow=tcp:{port} "
            f"--source-ranges={','.join(ranges)} --target-tags={s.network_tag} "
            f"--description={s.firewall_description} --quiet"
        ).split()
        msg = f"open tcp:{port} to tag {s.network_tag} for {purpose}"
        return self._g(HeadStep.FIREWALL_CREATE, msg, f"firewall-rules create {name}", *flags, m=True, sk=True)

    def _worker_pkg_actions(self, wheel: _LocalWheel) -> tuple[HeadAction, HeadAction]:
        assert self.spec.artifact_store_uri is not None
        uri = f"{self.spec.artifact_store_uri.rstrip('/')}/native-worker/{wheel.digest}/{wheel.filename}"
        proj = ("--project", self.spec.project)
        a1 = ("storage", "cp", _WHEEL_PLACEHOLDER, uri, *proj, "--quiet")
        a2 = ("storage", "objects", "describe", uri, *proj, "--format=value(generation)", "--quiet")
        g_msg = "read the staged object's generation, which pins the URI to these exact bytes"
        return (
            HeadAction(HeadStep.STAGE_WORKER_PACKAGE, f"publish the native-worker wheel to {uri}", a1, True),
            HeadAction(HeadStep.WORKER_PACKAGE_GENERATION, g_msg, a2),
        )

    def _stage_wheel_action(self, filename: str | None = None) -> HeadAction:
        fn = filename or staged_wheel_filename()
        wd = HEAD_WHEEL_DIR
        pd = HEAD_PREVIOUS_WHEEL_DIR
        cmd = (
            f'umask 077; install -d -m 0755 {wd} {pd}; for w in {wd}/*.whl; do [ -e "$w" ] && mv -f "$w" {pd}/; done; '
            f"ls -1t {pd}/*.whl 2>/dev/null | tail -n +{HEAD_WHEEL_RETENTION + 1} | xargs rm -f; "
            f"base64 -d > {wd}/{fn}; sha256sum {wd}/{fn} | cut -d' ' -f1"
        )
        return self._sh(HeadStep.STAGE_WHEEL, f"stage this Eyvan distribution into {wd}", cmd, m=True, s=True)

    def _verify_staged_wheel(self, *, sent: str, observed: str) -> None:
        if observed != sent:
            p1 = f"staged wheel digest {observed or '(none)'} does not match the {sent} that was sent;"
            raise HeadCommandError(
                HeadStep.STAGE_WHEEL, f"{p1} the upload was truncated or altered and was not installed"
            )

    def _tail_actions(self) -> tuple[HeadAction, ...]:
        svc = HEAD_SERVICE_NAME
        bp = HEAD_BOOTSTRAP_PATH
        inst = "this Eyvan distribution" if self.spec.stages_wheel else self.spec.package
        i_msg = f"install the Eyvan head bootstrap script as {bp}"
        i_cmd = f"sudo install -D -m 0700 -o root -g root /dev/stdin {bp}"
        b_msg = f"run the installer: virtual environment, {inst}, PostgreSQL, and the systemd unit"
        m_cmd = f"set -a; . {HEAD_ENVIRONMENT_PATH}; set +a; exec {HEAD_VENV_PATH}/bin/eyvan-migrate"
        s_msg = f"enable and restart {svc} so it runs the installed wheel and the current environment"
        s_cmd = f"sudo systemctl enable {svc} && sudo systemctl restart {svc}"
        return (
            self._ssh_action(HeadStep.INSTALL, i_msg, i_cmd, mutates=True, sends_stdin=True),
            self._ssh_action(HeadStep.BOOTSTRAP, b_msg, f"sudo {bp}", mutates=True),
            self._sh(HeadStep.MIGRATE, "run eyvan-migrate with the head's own environment", m_cmd, m=True),
            self._ssh_action(HeadStep.SERVICE_START, s_msg, s_cmd, mutates=True),
        )

    def _service_settled_action(self) -> HeadAction:
        svc = HEAD_SERVICE_NAME
        ag = HEAD_AGENT_SERVICE_NAME
        nr = "systemctl show -p NRestarts --value"
        script = (
            f"plane_before=$({nr} {svc}); agent_before=$({nr} {ag}); sleep {HEAD_SERVICE_SETTLE_S}; "
            f"plane_after=$({nr} {svc}); agent_after=$({nr} {ag}); "
            f"plane_state=$(systemctl is-active {svc} || true); agent_state=$(systemctl is-active {ag} || true); "
            'if [ "$plane_state" = active ] && [ "$agent_state" = active ] '
            '&& [ "$plane_before" = "$plane_after" ] && [ "$agent_before" = "$agent_after" ]; then echo active; else '
            f'echo "{svc}: ${{plane_state:-unknown}}, restart counts $plane_before -> $plane_after; '
            f'{ag}: ${{agent_state:-unknown}}, restart counts $agent_before -> $agent_after"; exit 3; fi'
        )
        msg = f"confirm {svc} and {ag} stay active for {HEAD_SERVICE_SETTLE_S}s"
        return self._ssh_action(HeadStep.SERVICE_VERIFY, msg, "sudo /bin/sh -ec " + shlex.quote(script))

    # -- provider boundary ------------------------------------------------

    def _run(
        self, action: HeadAction, *, stdin_text: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        t = self.command_timeout_s
        tm = f"gcloud exceeded {self.command_timeout_s:g}s"
        res = _invoke_gcloud(self._runner, action.step, action.args, timeout=t, msg=tm, stdin=stdin_text)
        if check and res.returncode != 0:
            raise HeadCommandError(action.step, _diagnostic(action, res))
        return res

    def _describe_json(
        self, action: HeadAction, resource: str, owner_err: str, owner: dict[str, str] | str
    ) -> JsonObject | None:
        from eyvan._internal.json_types import is_json_object

        res = self._run(action, check=False)
        if res.returncode != 0:
            if any(m in f"{res.stderr or ''}\n{res.stdout or ''}".lower() for m in ("not_found", "not found", "404")):
                return None
            raise HeadCommandError(action.step, _diagnostic(action, res))
        try:
            doc = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise HeadCommandError(action.step, f"gcloud returned invalid JSON for {resource}") from exc
        if not is_json_object(doc):
            raise HeadCommandError(action.step, f"gcloud returned a non-object description for {resource}")
        lb = doc.get("labels")
        ok_lb = isinstance(owner, dict) and is_json_object(lb) and all(lb.get(k) == v for k, v in owner.items())
        if not (ok_lb if isinstance(owner, dict) else doc.get("description") == owner):
            raise HeadOwnershipError(action.step, owner_err)
        return doc

    def _describe_instance(self) -> JsonObject | None:
        s = self.spec
        lbl = f"{HEAD_MANAGED_LABEL_KEY}={HEAD_MANAGED_LABEL_VALUE} and {HEAD_FLEET_LABEL_KEY}={s.fleet}"
        p1 = f"instance {s.instance_name} exists in {s.project}/{s.zone} without {lbl};"
        err = f"{p1} Eyvan did not create it and will not reconfigure it"
        return self._describe_json(self._act("instance_lookup"), s.instance_name, err, s.labels)

    def _describe_firewall(self, name: str) -> JsonObject | None:
        s = self.spec
        p1 = f"firewall rule {name} exists in {s.project} without the description {s.firewall_description!r};"
        err = f"{p1} Eyvan did not create it and will not change it"
        return self._describe_json(self._act("fw_lookup", name), name, err, s.firewall_description)

    def _check_ingress(
        self, ranges: tp.Iterable[str], step: HeadStep, field_name: str, suffix: str = "", *, allow_iap: bool = True
    ) -> None:
        for value in ranges:
            if allow_iap and value == IAP_TCP_FORWARDING_RANGE:
                continue
            try:
                _private_network(value, field_name=field_name)
            except ValueError as exc:
                raise HeadIngressError(step, f"{exc}{suffix}") from exc


def _source_ranges(rule: JsonObject | None) -> tuple[str, ...]:
    raw = rule.get("sourceRanges") if rule is not None else None
    return tuple(x for x in raw if isinstance(x, str)) if isinstance(raw, list) else ()


def _internal_address(instance: JsonObject) -> str | None:
    """Return the first non-empty internal IPv4 address on a described instance."""
    from eyvan._internal.json_types import is_json_object

    if not isinstance(interfaces := instance.get("networkInterfaces"), list):
        return None
    return next((v for i in interfaces if is_json_object(i) and isinstance(v := i.get("networkIP"), str) and v), None)


def _diagnostic(action: HeadAction, result: subprocess.CompletedProcess[str]) -> str:
    output = f"{result.stderr or ''}\n{result.stdout or ''}".strip()
    prefix = f"{action.summary} (gcloud exited with status {result.returncode})"
    return f"{prefix}: {output[:800]}" if output else prefix


def _run_cmd(
    opts: dict[str, tp.Any], fn: tp.Callable[[HeadProvisioner], T], *, require_egress: bool = False
) -> tuple[HeadSpec, T]:
    cfg = opts.pop("config_path")
    fleet = opts.pop("fleet")
    cleaned = {k: v for k, v in opts.items() if v is not None and v != ()}
    if not require_egress:
        cleaned.setdefault("egress", DEFAULT_HEAD_EGRESS)
    try:
        if cfg is not None:
            if fleet is not None:
                raise click.ClickException("--fleet names a head without a config file; pass one or the other")
            spec = HeadSpec.from_fleet_config(FleetConfigLoader().load(Path(str(cfg))), **cleaned)
        elif fleet is None:
            raise click.ClickException("eyvan head needs a fleet configuration file or --fleet with --project/--zone")
        elif missing := sorted(n for n in ("project", "region", "zone", "egress") if cleaned.get(n) is None):
            raise click.ClickException(f"--fleet requires {', '.join(f'--{n}' for n in missing)}")
        else:
            spec = HeadSpec(fleet=fleet, **cleaned)
        return spec, fn(HeadProvisioner(spec))
    except (ValueError, HeadError) as exc:
        raise click.ClickException(str(exc)) from exc


T = tp.TypeVar("T")
F = tp.TypeVar("F", bound=tp.Callable[..., tp.Any])
_opt = click.option
_EGRESS_CHOICE = click.Choice(BOOTSTRAP_EGRESS_MODES)


def _flag(name: str, help_text: str) -> tp.Callable[[F], F]:
    return _opt(name, is_flag=True, help=help_text)


def _head_target_options(*, include_port: bool = True, for_up: bool = False) -> tp.Callable[[F], F]:
    def decorator(func: F) -> F:
        if not for_up:
            func = _opt("--network", help="VPC network the head joined. [default: default]")(func)
            if include_port:
                func = _opt("--port", type=int, help=f"Control-plane port. [default: {DEFAULT_HEAD_PORT}]")(func)
        for flag, base, field in (
            ("--zone", "GCP zone", "zone"),
            ("--region", "GCP region", "region"),
            ("--project", "GCP project that owns the head", "project"),
        ):
            func = _opt(flag, help=f"{base}; defaults to the fleet's provider.{field}." if for_up else f"{base}.")(func)
        func = _opt("--fleet", help="Name the head without a fleet file; requires --project, --region and --zone.")(func)
        return click.argument("config_path", required=False, type=click.Path(dir_okay=False, path_type=str))(func)

    return decorator


@click.group("head")
def head_group() -> None:
    """Stand up and operate one Eyvan control-plane head on GCP.

    Sequencing, ownership refusals, idempotence, ingress scope and failure
    handling are covered against an injected command boundary, and the create
    path has run against a real GCP project: a head has been provisioned,
    adopted on a re-run, and used to dispatch a multislice workload.

    What that does not cover is every option this group accepts. A flag no live
    run has passed -- another egress mode, an external database, an OIDC issuer
    -- is tested only against the injected boundary. ``--dry-run`` prints the
    exact gcloud invocations, and reading it first costs nothing.
    """


_EGRESS_HELP = "How the head reaches package and Google endpoints; defaults to the fleet's provider_options value."
_SRC_HELP = "Restrict control-plane ingress to these internal CIDRs instead of discovering the VPC's subnets."
_IAP_HELP = "Manage an SSH ingress rule for Google's IAP forwarding range and tunnel through it."
_TRUST_HELP = (
    "Let this org/project submit serialized callables; repeatable. "
    "Without it a head with an issuer refuses every @execute submission with 403."
)


@head_group.command("up")
@_head_target_options(for_up=True)
@_opt("--machine-type", help=f"Head machine type. [default: {DEFAULT_HEAD_MACHINE_TYPE}]")
@_opt("--port", type=int, help=f"Control-plane port. [default: {DEFAULT_HEAD_PORT}]")
@_opt("--network", help="VPC network the head joins. [default: default]")
@_opt("--subnet", "subnetwork", help="Subnetwork the head joins.")
@_opt("--egress", type=_EGRESS_CHOICE, help=_EGRESS_HELP)
@_opt("--package", help=f"Package specification installed on the head. [default: {DEFAULT_HEAD_PACKAGE}]")
@_opt("--database-url", help="Use an existing PostgreSQL instead of installing one on the head.")
@_opt("--artifact-store-uri", help="Set EYVAN_ARTIFACT_STORE_URI, normally a gs:// prefix.")
@_opt("--oidc-issuer", help="Set EYVAN_OIDC_ISSUER; without it the head refuses every request with 401.")
@_opt("--oidc-audience", help="Set EYVAN_OIDC_AUDIENCE. [default: eyvan]")
@_flag(
    "--allow-insecure-artifact-http",
    "Let callables carry artifact capability tokens over plain HTTP. This head terminates no TLS, "
    "so without it every @execute submission is refused. Only defensible because ingress is VPC-only.",
)
@_opt("--trust-callable-project", "trusted_callable_projects", multiple=True, help=_TRUST_HELP)
@_opt("--service-account", help="Service account attached to the head VM.")
@_opt("--source-range", "source_ranges", multiple=True, help=_SRC_HELP)
@_opt("--boot-disk-size", "boot_disk_size_gb", type=int, help="Head boot disk size in GB. [default: 50]")
@_opt("--iap-ssh/--no-iap-ssh", default=True, show_default=True, help=_IAP_HELP)
@_flag(
    "--spot",
    "Run the head VM on Spot capacity, for development and qualification planes. GCP may stop it at any time; "
    "its disk and database survive, and starting the VM again resumes the plane.",
)
@_flag("--team", "Write `team: true` into the head's platform file so the plane serves team accounts.")
@_flag("--rotate-secrets", "Regenerate this head's credentials instead of keeping them.")
@_flag("--dry-run", "Print every action and resource name, changing nothing.")
@_flag("--yes", "Confirm creating GCP resources without prompting.")
@json_option("Emit the plan or the non-secret result as JSON.")
def head_up(**opts: tp.Any) -> None:
    """Provision a control-plane head and leave it running under systemd.

    Creates or adopts one labelled CPU VM, restricts ingress on the
    control-plane port to the VPC's own internal ranges, generates the
    credentials the server refuses to start without, migrates the schema, and
    enables the unit. Running it twice adopts the head it created and keeps that
    head's credentials; it refuses a same-named VM it does not own.

    This path has run against a real GCP project. Options no live run has
    passed are not qualified by that; ``--dry-run`` prints the exact gcloud
    invocations for those, and reading it first costs nothing.
    """
    rotate_secrets, dry_run, yes, as_json = (opts.pop(k) for k in ("rotate_secrets", "dry_run", "yes", "as_json"))
    opts.update((k, tuple(opts.get(k) or ())) for k in ("trusted_callable_projects", "source_ranges"))
    opts.update((k, opts.get(k) or None) for k in ("spot", "team"))

    def _run(prov: HeadProvisioner) -> HeadUpResult | HeadPlan:
        if dry_run:
            return prov.plan()
        if not yes:
            if not _attr("is_interactive")():
                raise click.ClickException("eyvan head up requires --yes outside a terminal")
            console = _attr("autoscale_console")(err=as_json)
            for line in prov.plan().render_lines():
                console.print(line, highlight=False)
            prompt = f"Create the {prov.spec.instance_name} control plane"
            if not _attr("Confirm").ask(prompt, default=False, console=console):
                raise click.Abort()
        return prov.up(rotate_secrets=rotate_secrets)

    spec, out = _run_cmd(opts, _run, require_egress=True)
    if as_json:
        emit_json(out.as_document())
    elif isinstance(out, HeadPlan):
        emit_lines(out.render_lines())
    else:
        notes = (out.dashboard_note,) if out.dashboard_note is not None else ()
        hdr = f"Head {spec.instance_name} is {out.service_state} at {out.url}"
        emit_lines((hdr, f"Control-plane ingress is restricted to {', '.join(out.source_ranges)}.", *notes))
        for k in ("authentication_warning", "callable_trust_warning", "artifact_store_warning", "wheelhouse_warning"):
            if (w := getattr(out, k)) is not None:
                click.echo(w, err=True)
        click.echo(f"Next: {out.next_command}")


@head_group.command("status")
@_head_target_options()
@json_option("Emit the observed head state as JSON.")
def head_status(**opts: tp.Any) -> None:
    """Report the head's instance state, ingress scope, and unit state."""
    as_json = opts.pop("as_json")
    spec, res = _run_cmd(opts, lambda p: p.status())
    if as_json:
        emit_json(res.as_document())
    elif not res.exists:
        click.echo(f"No head named {spec.instance_name} in {spec.project}/{spec.zone}.")
    else:
        hdr = f"{spec.instance_name}: {res.instance_status} at {res.address}"
        svc = res.service_state or "unknown"
        ing = ", ".join(res.source_ranges) or "no managed rule"
        emit_lines((hdr, f"  service       {svc}", f"  ingress       {ing}"))


@head_group.command("rollback")
@_head_target_options()
@_flag("--yes", "Confirm replacing the running control-plane build.")
def head_rollback(**opts: tp.Any) -> None:
    """Reinstall the wheel this head ran before its current one.

    Verified by the build digest the head reports after restarting, not by
    whether systemd calls the unit active -- a unit is active the moment its
    process starts, which says nothing about which build it is.
    """
    yes = opts.pop("yes")
    spec, build = _run_cmd(opts, lambda p: p.rollback(confirmed=yes))
    click.echo(f"{spec.instance_name} rolled back; now running build {build}")


@head_group.command("down")
@_head_target_options(include_port=False)
@_flag("--dry-run", "Print what teardown would delete, changing nothing.")
@_flag("--yes", "Required. Confirm destroying this control plane and its state.")
@json_option("Emit the teardown result as JSON.")
def head_down(**opts: tp.Any) -> None:
    """Delete an Eyvan-owned head and its managed firewall rules.

    The head's database lives on the head, so this destroys durable
    control-plane state. ``--yes`` is required and is never inferred from a
    terminal.
    """
    dry_run, yes, as_json = (opts.pop(k) for k in ("dry_run", "yes", "as_json"))
    spec, res = _run_cmd(opts, lambda p: None if dry_run else p.down(confirmed=yes))
    if res is None:
        ssh = (spec.ssh_firewall_rule_name,) if spec.iap_ssh else ()
        names = sorted((spec.instance_name, spec.firewall_rule_name, *ssh))
        msg = f"eyvan head down would delete: {', '.join(names)}"
        if as_json:
            emit_json({"dry_run": True, "would_delete": names})
        else:
            click.echo(msg)
    elif as_json:
        emit_json(res.as_document())
    elif not res.deleted_instance and not res.deleted_firewall_rules:
        click.echo(f"No Eyvan-owned head named {spec.instance_name} in {spec.project}/{spec.zone}.")
    else:
        click.echo(f"Deleted {spec.instance_name} and {len(res.deleted_firewall_rules)} managed firewall rule(s).")


def register_head_commands(group: click.Group) -> None:
    """Attach control-plane head commands to the root CLI."""
    group.add_command(head_group)


__all__ = (
    "BOOTSTRAP_EGRESS_MODES",
    "DEFAULT_HEAD_MACHINE_TYPE",
    "DEFAULT_HEAD_PORT",
    "HEAD_ENVIRONMENT_PATH",
    "HEAD_FIREWALL_DESCRIPTION_PREFIX",
    "HEAD_FLEET_LABEL_KEY",
    "HEAD_MANAGED_LABEL_KEY",
    "HEAD_MANAGED_LABEL_VALUE",
    "HEAD_SERVICE_NAME",
    "IAP_TCP_FORWARDING_RANGE",
    "UNRESOLVED_SOURCE_RANGES",
    "HeadAction",
    "HeadCommandError",
    "HeadCommandRunner",
    "HeadDownResult",
    "HeadError",
    "HeadIngressError",
    "HeadOwnershipError",
    "HeadPlan",
    "HeadProvisioner",
    "HeadSecrets",
    "HeadSpec",
    "HeadStatusResult",
    "HeadStep",
    "HeadUpResult",
    "head_down",
    "head_group",
    "head_status",
    "head_up",
    "register_head_commands",
    "render_head_bootstrap_script",
)
