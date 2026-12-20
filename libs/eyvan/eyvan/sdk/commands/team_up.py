# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""On-host installer for a team-mode Eyvan control plane (``sudo eyvan team up``)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import sys
import time
import typing as tp
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click

from eyvan.sdk.commands.common import emit_json, emit_lines, json_option

if tp.TYPE_CHECKING:
    import subprocess

    from eyvan.sdk.commands.head import HostInstallSpec

TEAM_PLANE_PORT = 8443
HEALTH_TIMEOUT_S = 120.0
HEALTH_INTERVAL_S = 2.0
TEAM_ENVIRONMENT_PATH = "/etc/eyvan/plane.env"
TEAM_SERVICE_USER = "eyvan"
TEAM_SERVICE_NAME = "eyvan-plane.service"
TEAM_BOOTSTRAP_PATH = "/opt/eyvan/team-bootstrap.sh"
TEAM_ARTIFACT_DIR = "/var/lib/eyvan/managed-artifacts"
TEAM_FIREWALL_TAG = "eyvan-team-plane"
GCE_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/"
_BASE_ENV = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8", "HOME": "/root"}
_SUBJECT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_DNS_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_WHEEL_RE = re.compile(r"^/[A-Za-z0-9._+/-]+\.whl$")
filesystem_root = Path("/")
TeamUpStep = StrEnum(
    "TeamUpStep", "PREFLIGHT ENVIRONMENT PLATFORM INSTALL MIGRATE SERVICE HEALTH CERTIFICATE BOOTSTRAP_ADMIN"
)


def _head() -> tp.Any:
    from eyvan.sdk.commands import head

    return head


class TeamUpError(RuntimeError):
    """Raised when one ``eyvan team up`` step fails without leaking secrets."""

    def __init__(self, step: TeamUpStep, detail: str):
        self.step = step
        self.detail = detail
        super().__init__(f"eyvan team up {step.value.replace('_', ' ')} failed: {detail}")


def run_host_command(
    args: tp.Sequence[str], *, env: tp.Mapping[str, str], timeout: float, stream: bool
) -> subprocess.CompletedProcess[str]:
    """Run one host command with ``env`` and ``DEVNULL`` stdin."""
    import subprocess

    from eyvan._internal.subprocess_env import provider_cli_env

    fd: int | None = None
    if stream:
        with contextlib.suppress(AttributeError, OSError, ValueError):
            fd = sys.stderr.fileno()
    io_kw: dict[str, tp.Any] = {"stdout": fd, "stderr": fd} if fd is not None else {"capture_output": True}
    io_kw.update(stdin=subprocess.DEVNULL, text=True, timeout=timeout, check=False)
    return subprocess.run(list(args), env=provider_cli_env(env), **io_kw)


def read_gce_metadata(path: str, *, timeout: float = 2.0) -> str | None:
    """Return one GCE metadata value bypassing proxies, or ``None`` off GCE."""
    import urllib.request as ur

    req = ur.Request(GCE_METADATA_URL + path, headers={"Metadata-Flavor": "Google"})
    try:
        with ur.build_opener(ur.ProxyHandler({})).open(req, timeout=timeout) as r:
            return (r.read(4096).decode().strip() or None) if r.headers.get("Metadata-Flavor") == "Google" else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def probe_health(address: str, port: int, ca_path: Path, timeout: float) -> bool:
    """Return whether ``GET /healthz`` on loopback answers 200 over TLS verified for ``address``."""
    import socket
    import ssl

    try:
        ctx = ssl.create_default_context(cafile=str(ca_path))
        ctx.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)
        conn = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        with conn as raw, ctx.wrap_socket(raw, server_hostname=address) as ch:
            ch.sendall(f"GET /healthz HTTP/1.1\r\nHost: {address}:{port}\r\nConnection: close\r\n\r\n".encode())
            data = b""
            while len(data) < 65536 and (chunk := ch.recv(4096)):
                data += chunk
    except (OSError, ssl.SSLError, ValueError):
        return False
    status = data.split(b"\r\n", 1)[0].split()
    return len(status) >= 2 and status[1] == b"200"


def effective_uid() -> int:
    return os.geteuid()


@dataclass(frozen=True, slots=True)
class GceFacts:
    """Best-effort metadata discovered from the GCE metadata server."""

    external_ip: str | None = None
    instance: str | None = None
    zone: str | None = None
    network: str | None = None


def discover_gce(fetch: tp.Callable[[str], str | None]) -> GceFacts:
    """Read VM external IP, name, zone, and network from GCE metadata."""
    if (inst := fetch("instance/name")) is None:
        return GceFacts()
    ip = fetch("instance/network-interfaces/0/access-configs/0/external-ip")
    z = fetch("instance/zone")
    net = fetch("instance/network-interfaces/0/network")
    zv, nv = ((v.rsplit("/", 1)[-1] or None) if v else None for v in (z, net))
    return GceFacts(ip, inst, zv, nv)


def resolve_address(explicit: str | None, facts: GceFacts) -> str:
    """Return ``--address`` when given, else this VM's external IP, else raise ``TeamUpError``."""
    if resolved := explicit or facts.external_ip:
        return resolved
    p1 = "no --address was given and this machine reported no external IP (not a GCE VM, or one without an"
    raise TeamUpError(TeamUpStep.PREFLIGHT, f"{p1} external address); pass --address with the IP people will connect to")


@dataclass(frozen=True, slots=True)
class TeamUpSpec:
    """Validated parameters for one on-host team plane."""

    address: str
    admin: str
    package: str | None = None
    wheel: str | None = None
    port: int = TEAM_PLANE_PORT
    dns_name: str | None = None
    source_ranges: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        import ipaddress

        h = _head()
        pkg = self.package
        whl = self.wheel
        dns = self.dns_name
        req = h._require
        try:
            ip = ipaddress.ip_address(self.address)
        except ValueError as exc:
            raise ValueError(f"--address {self.address!r} must be an IP address; put a host name in --dns-name") from exc
        h._check_num(self.port, "--port must be between 1 and 65535", integer=True, lo=1, hi=65535)
        req(isinstance(ip, ipaddress.IPv4Address), "--address must be IPv4; use --dns-name for an IPv6-reachable name")
        ok_ip = not (ip.is_loopback or ip.is_unspecified or ip.is_multicast)
        req(ok_ip, f"--address {self.address} is not an address other machines can reach")
        adm_msg = f"admin user name {self.admin!r} must match [a-z0-9][a-z0-9._-]{{0,63}}"
        req(bool(_SUBJECT_RE.fullmatch(self.admin)), adm_msg)
        req(dns is None or bool(_DNS_RE.fullmatch(dns)), f"--dns-name {dns!r} is not a lower-case DNS name")
        req((pkg is None) != (whl is None), "exactly one of a package requirement or a wheel path is required")
        whl_msg = f"--wheel {whl!r} must be an absolute path to a .whl without spaces or quotes"
        req(whl is None or bool(_WHEEL_RE.fullmatch(whl)), whl_msg)
        ok_pkg = pkg is None or (bool(pkg.strip()) and pkg == pkg.strip())
        req(ok_pkg, "package requirement must be a non-empty trimmed string")
        for val in self.source_ranges:
            try:
                ipaddress.ip_network(val, strict=False)
            except ValueError as exc:
                raise ValueError(f"--source-range {val!r} is not a CIDR range") from exc

    @property
    def host(self) -> str:
        return self.dns_name or self.address

    @property
    def public_url(self) -> str:
        return f"https://{self.host}:{self.port}"

    def host_install(self) -> HostInstallSpec:
        t = shlex.quote(self.wheel or self.package or "")
        u = TEAM_SERVICE_USER
        ep = TEAM_ENVIRONMENT_PATH
        args = (self.port, t, self.wheel is not None, True, u, ep, "Eyvan team control plane", "team plane")
        return _head().HostInstallSpec(*args)

    def as_document(self) -> dict[str, tp.Any]:
        ex = dict(install=self.wheel or self.package, service=TEAM_SERVICE_NAME, service_user=TEAM_SERVICE_USER)
        return _head()._doc(self, "address admin dns_name port public_url", **ex, source_ranges=list(self.source_ranges))


@dataclass(frozen=True, slots=True)
class TeamPlaneSecrets:
    """Credentials generated once for a team plane and preserved across re-runs."""

    metrics_token: str
    artifact_token_key: str
    database_password: str

    @staticmethod
    def _kept(value: str | None, minimum: int) -> str | None:
        return value if value and len(value) >= minimum and _TOKEN_RE.fullmatch(value) else None

    def __post_init__(self) -> None:
        for name, lo in (("metrics_token", 32), ("artifact_token_key", 32), ("database_password", 24)):
            if self._kept(getattr(self, name), lo) is None:
                raise ValueError(f"{name} must be at least {lo} URL-safe base64 characters")

    @classmethod
    def from_environment(cls, existing: tp.Mapping[str, str]) -> TeamPlaneSecrets:
        import secrets
        import urllib.parse

        pw: str | None = None
        with contextlib.suppress(ValueError):
            raw = urllib.parse.urlsplit(existing.get("EYVAN_DATABASE_URL", "")).password
            pw = cls._kept(urllib.parse.unquote(raw) if raw else None, 24)
        k = cls._kept
        g = existing.get
        t = secrets.token_urlsafe
        return cls(k(g("EYVAN_METRICS_TOKEN"), 32) or t(32), k(g("EYVAN_ARTIFACT_TOKEN_KEY"), 32) or t(32), pw or t(24))

    def __repr__(self) -> str:
        return "TeamPlaneSecrets(metrics_token=***, artifact_token_key=***, database_password=***)"

    def values(self) -> tuple[str, ...]:
        return (self.metrics_token, self.artifact_token_key, self.database_password)

    def database_url(self) -> str:
        return f"postgresql+asyncpg://eyvan:{self.database_password}@127.0.0.1:5432/eyvan"


def plane_environment(spec: TeamUpSpec, s: TeamPlaneSecrets) -> dict[str, str]:
    """Return infrastructure-only environment variables for the team plane."""
    kw = dict(public_url=spec.public_url, database_url=s.database_url(), metrics_token=s.metrics_token)
    kw.update(artifact_token_key=s.artifact_token_key, artifact_store_uri=TEAM_ARTIFACT_DIR)
    return _head().host_plane_environment(**kw)


def merged_platform_yaml(existing: str | None) -> str:
    """Merge ``team: true`` into ``platform.yaml`` while preserving other sections and validating."""
    import yaml

    from eyvan._internal.platform import EyvanPlatformConfig

    S = TeamUpStep.PLATFORM
    path = _head().PLATFORM_CONFIG_PATH
    try:
        loaded = yaml.safe_load(existing) if existing and existing.strip() else None
    except yaml.YAMLError as exc:
        raise TeamUpError(S, f"{path} is not valid YAML: {exc}") from exc
    if loaded is not None and not isinstance(loaded, dict):
        raise TeamUpError(S, f"{path} must be a mapping")
    doc = dict(loaded or {})
    merged = {"version": doc.pop("version", 1), "team": True, **{k: v for k, v in doc.items() if k != "team"}}
    rendered = yaml.safe_dump(merged, sort_keys=False, default_flow_style=False)
    try:
        EyvanPlatformConfig.from_document(yaml.safe_load(rendered))
    except ValueError as exc:
        raise TeamUpError(S, f"{path}: {exc}") from exc
    return rendered


def render_team_bootstrap_script(spec: TeamUpSpec) -> str:
    """Render the credential-free idempotent root installer script."""
    head = _head()
    host = spec.host_install()
    user = TEAM_SERVICE_USER
    dns_line = (f"head_dns_name={shlex.quote(spec.dns_name)}",) if spec.dns_name is not None else ()
    hdr = "# TLS for the plane listener, under a CA this host owns and keeps across re-runs."
    addr = (hdr, f"head_address={shlex.quote(spec.address)}", *dns_line)
    prereqs = f"""\
chown root:root {TEAM_ENVIRONMENT_PATH}
chmod 0600 {TEAM_ENVIRONMENT_PATH}

for _pkg in python3 openssl; do
  if ! command -v "$_pkg" >/dev/null 2>&1; then
    eyvan_apt_get update
    eyvan_apt_get install -y --no-install-recommends "$_pkg"
  fi
done
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo 'eyvan team up needs python3 >= 3.11 on this host (Debian 12+ or Ubuntu 24.04+)' >&2
  exit 1
fi"""
    tail = f"""\
install -d -o {user} -g {user} -m 0750 {TEAM_ARTIFACT_DIR}
cat >/etc/systemd/system/{TEAM_SERVICE_NAME} <<'TEAM_PLANE_UNIT_EOF'
{head.host_server_unit(host)}
TEAM_PLANE_UNIT_EOF
chmod 0644 /etc/systemd/system/{TEAM_SERVICE_NAME}
systemctl daemon-reload
"""
    tls = head.host_tls_lines(address_lines=addr, group=user, dns_name=spec.dns_name is not None)
    parts = (*head.host_prelude_lines(host), *prereqs.split("\n"), *tls, *head.host_venv_lines(host))
    return "\n".join((*parts, *head.host_postgres_lines(host), *tail.split("\n")))


def _firewall_commands(spec: TeamUpSpec, facts: GceFacts) -> tuple[str, ...]:
    ranges = ",".join(spec.source_ranges) or "YOUR_CIDR"
    t = TEAM_FIREWALL_TAG
    net = facts.network or "default"
    fw = [*f"gcloud compute firewall-rules create eyvan-team-plane-{spec.port} --network".split(), net]
    fw += [*f"--direction INGRESS --allow tcp:{spec.port} --source-ranges".split(), ranges, "--target-tags", t]
    inst = facts.instance or "INSTANCE"
    zone = facts.zone or "ZONE"
    tag = [*"gcloud compute instances add-tags".split(), inst, "--zone", zone, "--tags", t]
    return (shlex.join(fw), shlex.join(tag))


@dataclass(frozen=True, slots=True)
class TeamUpResult:
    """Outcome of one ``eyvan team up`` run."""

    spec: TeamUpSpec
    fingerprint: str
    invite_url: str | None
    invite_expires_at: str | None
    firewall: tuple[str, ...]

    @property
    def admin_existed(self) -> bool:
        return self.invite_url is None

    @property
    def login_command(self) -> str:
        cmd = ("eyvan", "login", self.spec.public_url, "--username", self.spec.admin, "--fingerprint", self.fingerprint)
        return shlex.join(cmd)

    def as_document(self) -> dict[str, tp.Any]:
        keys = "admin_existed fingerprint invite_expires_at invite_url login_command"
        s = self.spec
        d = _head()._doc(self, keys, admin=s.admin, service=TEAM_SERVICE_NAME, url=s.public_url)
        return {**d, "firewall_commands": list(self.firewall)}

    def render_lines(self) -> tuple[str, ...]:
        if self.invite_url is None:
            p1 = "This plane already has team accounts, so no invite was created. A fleet admin invites people"
            invite: tuple[str, ...] = (f"{p1} from Settings -> Users or with `eyvan users invite`.",)
        else:
            exp = f"First admin invite for {self.spec.admin} (expires {self.invite_expires_at})."
            msg = "Open it once, privately, and choose a password -- it is shown only here:"
            invite = (exp, msg, f"  {self.invite_url}")
        hdr = (f"Eyvan team plane is up at {self.spec.public_url}", f"Certificate fingerprint: {self.fingerprint}", "")
        mid = ("", "Then, on your own machine:", f"  {self.login_command}", "")
        fw_hdr = f"Open TCP {self.spec.port} to the people who use this plane (nothing was changed for you):"
        return (*hdr, *invite, *mid, fw_hdr, *(f"  {cmd}" for cmd in self.firewall))


class TeamUpInstaller:
    """Execute on-host team-plane installation through an injected command runner."""

    def __init__(
        self,
        spec: TeamUpSpec,
        *,
        runner: tp.Callable[..., subprocess.CompletedProcess[str]] | None = None,
        facts: GceFacts | None = None,
        root: Path = Path("/"),
        health: tp.Callable[[str, int, Path, float], bool] | None = None,
        sleep: tp.Callable[[float], None] = time.sleep,
        clock: tp.Callable[[], float] = time.monotonic,
        health_timeout_s: float = HEALTH_TIMEOUT_S,
    ):
        self.spec = spec
        self._runner = runner
        self._facts = facts or GceFacts()
        self._root = root
        self._health = health
        self._sleep = sleep
        self._clock = clock
        self._health_timeout_s = health_timeout_s
        self._redact: tuple[str, ...] = ()

    def path(self, absolute: str | Path) -> Path:
        return self._root / str(absolute).lstrip("/")

    def _read(self, absolute: str) -> str | None:
        try:
            return self.path(absolute).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise TeamUpError(TeamUpStep.PREFLIGHT, f"cannot read {absolute}: {exc.strerror or exc}") from exc

    def _refuse_head(self) -> None:
        if self.path(head_env := _head().HEAD_ENVIRONMENT_PATH).exists():
            p1 = f"{head_env} exists: this host runs a plane installed by `eyvan head up`, which shares"
            raise TeamUpError(
                TeamUpStep.PREFLIGHT, f"{p1} the venv, TLS and database; manage it with `eyvan head up --team` instead"
            )

    def plan(self) -> dict[str, tp.Any]:
        """Return the redacted dry-run plan without modifying the host."""
        from eyvan._internal.plane_tls import HEAD_CONTROL_PLANE_CA_PATH as CA_PATH

        head = _head()
        s = self.spec
        platform_existing = None
        self._refuse_head()
        with contextlib.suppress(TeamUpError):
            platform_existing = self._read(head.PLATFORM_CONFIG_PATH)
        env = plane_environment(s, TeamPlaneSecrets("x" * 32, "x" * 32, "x" * 24))
        venv = f"{head.HEAD_VENV_PATH}/bin"
        svc = TEAM_SERVICE_NAME
        hp = f"https://{s.address}:{s.port}/healthz"
        steps = [
            f"write {TEAM_ENVIRONMENT_PATH} (root, 0600); existing secrets are kept",
            f"set `team: true` in {head.PLATFORM_CONFIG_PATH}, keeping its other sections",
            f"write {TEAM_BOOTSTRAP_PATH} and run it: packages, user {TEAM_SERVICE_USER}, TLS, venv, PostgreSQL, {svc}",
            f"{venv}/eyvan-migrate with the plane's environment",
            f"systemctl enable {svc} && systemctl restart {svc}",
            f"wait for {hp} (via 127.0.0.1, verified against {CA_PATH})",
            f"{venv}/eyvan-server bootstrap-admin --username {s.admin} --team --json",
        ]
        redacted = {k: "***" if k in head.HOST_PLANE_SECRET_KEYS else v for k, v in sorted(env.items())}
        doc = dict(
            dry_run=True,
            spec=s.as_document(),
            steps=steps,
            environment=redacted,
            platform_yaml=merged_platform_yaml(platform_existing),
            script=render_team_bootstrap_script(s),
            firewall_commands=list(_firewall_commands(s, self._facts)),
        )
        return doc

    def up(self) -> TeamUpResult:
        """Install, migrate, start, verify, and bootstrap the team plane."""
        from eyvan._internal.owner_only_store import atomic_write_text as write_text
        from eyvan._internal.plane_tls import HEAD_CONTROL_PLANE_CA_PATH as CA_PATH
        from eyvan.sdk.team_credentials import certificate_fingerprint, display_fingerprint

        head = _head()
        s = self.spec
        self._refuse_head()
        platform = merged_platform_yaml(self._read(head.PLATFORM_CONFIG_PATH))
        pts = (ln.partition("=") for ln in (self._read(TEAM_ENVIRONMENT_PATH) or "").splitlines())
        existing = {k.strip(): v.strip() for k, sep, v in pts if sep and k.strip() and not k.lstrip().startswith("#")}
        plane_secrets = TeamPlaneSecrets.from_environment(existing)
        self._redact = plane_secrets.values()
        environment = plane_environment(s, plane_secrets)
        try:
            for d in ("/etc/eyvan", "/opt/eyvan"):
                target = self.path(d)
                target.mkdir(parents=True, exist_ok=True)
                os.chmod(target, 0o755)
            env_text = "".join(f"{k}={v}\n" for k, v in sorted(environment.items()))
            write_text(self.path(TEAM_ENVIRONMENT_PATH), env_text, mode=0o600, private_parent=False)
        except OSError as exc:
            raise TeamUpError(TeamUpStep.ENVIRONMENT, f"cannot write {TEAM_ENVIRONMENT_PATH}: {exc}") from exc
        try:
            script = render_team_bootstrap_script(s)
            write_text(self.path(head.PLATFORM_CONFIG_PATH), platform, mode=0o644, private_parent=False)
            write_text(self.path(TEAM_BOOTSTRAP_PATH), script, mode=0o700, private_parent=False)
        except OSError as exc:
            raise TeamUpError(TeamUpStep.PLATFORM, f"cannot write the platform file or installer: {exc}") from exc
        child = {**_BASE_ENV, **environment}
        venv = f"{head.HEAD_VENV_PATH}/bin"
        for step, args, env, timeout, stream in (
            (TeamUpStep.INSTALL, ("/bin/bash", TEAM_BOOTSTRAP_PATH), _BASE_ENV, 3600.0, True),
            (TeamUpStep.MIGRATE, (f"{venv}/eyvan-migrate",), child, 600.0, False),
            (TeamUpStep.SERVICE, ("systemctl", "enable", TEAM_SERVICE_NAME), _BASE_ENV, 120.0, False),
            (TeamUpStep.SERVICE, ("systemctl", "restart", TEAM_SERVICE_NAME), _BASE_ENV, 120.0, False),
        ):
            self._run(step, args, env, timeout, stream=stream)
        deadline = self._clock() + self._health_timeout_s
        ca = self.path(CA_PATH)
        while not (self._health or probe_health)(s.address, s.port, ca, 5.0):
            if self._clock() >= deadline:
                msg = f"{TEAM_SERVICE_NAME} did not answer /healthz over TLS within {self._health_timeout_s:g}s"
                raise TeamUpError(TeamUpStep.HEALTH, f"{msg}; read `journalctl -u {TEAM_SERVICE_NAME} -n 100`")
            self._sleep(HEALTH_INTERVAL_S)
        cert = head.HEAD_TLS_CERT_PATH
        try:
            fp = display_fingerprint(certificate_fingerprint(self.path(cert).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise TeamUpError(TeamUpStep.CERTIFICATE, f"cannot read {cert}: {exc}") from exc
        cmd = (f"{venv}/eyvan-server", "bootstrap-admin", "--username", s.admin, "--team", "--json")
        res = self._run(TeamUpStep.BOOTSTRAP_ADMIN, cmd, child, 120.0, check=False)
        invite: tuple[str | None, str | None] = (None, None)
        if res.returncode != 0 and "already has team accounts" not in (res.stderr or ""):
            raise TeamUpError(
                TeamUpStep.BOOTSTRAP_ADMIN, f"bootstrap-admin exited {res.returncode}{self._diagnostic(res)}"
            )
        if res.returncode == 0:
            try:
                doc = json.loads((res.stdout or "").strip().splitlines()[-1])
                raw_url = doc["url"]
                raw_exp = doc.get("expires_at")
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise TeamUpError(TeamUpStep.BOOTSTRAP_ADMIN, "bootstrap-admin printed no JSON result") from exc
            if not isinstance(raw_url, str) or not raw_url.startswith(f"{s.public_url}/"):
                raise TeamUpError(
                    TeamUpStep.BOOTSTRAP_ADMIN, f"bootstrap-admin returned a link that is not under {s.public_url}"
                )
            invite = (raw_url, raw_exp if isinstance(raw_exp, str) else None)
        return TeamUpResult(s, fp, *invite, _firewall_commands(s, self._facts))

    def _run(
        self, step: TeamUpStep, args: tp.Sequence[str], env: tp.Mapping[str, str], timeout: float, **kw: bool
    ) -> subprocess.CompletedProcess[str]:
        import subprocess

        try:
            res = (self._runner or run_host_command)(args, env=env, timeout=timeout, stream=kw.get("stream", False))
        except FileNotFoundError as exc:
            raise TeamUpError(step, f"{args[0]} is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise TeamUpError(step, f"{shlex.join(args)} exceeded {timeout:g}s") from exc
        except OSError as exc:
            raise TeamUpError(step, f"could not start {args[0]}: {exc}") from exc
        if kw.get("check", True) and res.returncode != 0:
            raise TeamUpError(step, f"{shlex.join(args)} exited {res.returncode}{self._diagnostic(res)}")
        return res

    def _diagnostic(self, res: subprocess.CompletedProcess[str]) -> str:
        text = "\n".join(p for p in (res.stderr or "", res.stdout or "") if p).strip()
        for value in self._redact:
            text = text.replace(value, "***")
        return f": {text[-1500:]}" if text else ""


@click.group("team")
def team_group() -> None:
    """Manage a team-mode Eyvan plane and inspect the project calendar."""


_opt = click.option
_WHEEL_TYPE = click.Path(exists=True, dir_okay=False, resolve_path=True)
_SRC_HELP = "CIDR allowed to reach the port, used in the printed firewall command; repeatable."


@team_group.command("up")
@_opt("--address", help="IPv4 address people connect to. [default: this GCE VM's external IP]")
@_opt("--dns-name", help="DNS name that resolves to the address; also put in the certificate.")
@_opt("--port", type=click.IntRange(1, 65535), default=TEAM_PLANE_PORT, show_default=True, help="HTTPS port.")
@_opt("--admin", help="User name of the first admin. [default: the account that ran sudo]")
@_opt("--wheel", type=_WHEEL_TYPE, help="Install this Eyvan wheel instead of this Eyvan version from the package index.")
@_opt("--source-range", "source_ranges", multiple=True, help=_SRC_HELP)
@_opt("--dry-run", is_flag=True, help="Print the plan and installer with secrets redacted; change nothing.")
@json_option("Emit the plan or the result as JSON.")
def team_up(**opts: tp.Any) -> None:
    """Install a team-mode Eyvan plane on this Debian/Ubuntu host (run with sudo).

    Installs PostgreSQL, a venv with Eyvan, a private CA and server certificate,
    and the eyvan-plane systemd unit; then prints the certificate fingerprint,
    the first admin's one-time invite link and the `eyvan login` command.
    Running it again keeps the secrets, the CA and existing accounts.
    """
    dry_run = opts["dry_run"]
    as_json = opts["as_json"]
    admin = opts["admin"]
    wheel = opts["wheel"]
    if not dry_run and effective_uid() != 0:
        raise click.ClickException("eyvan team up changes this machine and must run as root: sudo eyvan team up")
    sudo_user = (os.environ.get("SUDO_USER") or "").strip().lower()
    resolved_admin = admin.strip().lower() if admin else (sudo_user if sudo_user and sudo_user != "root" else None)
    if resolved_admin is None:
        raise click.ClickException("pass --admin USERNAME (no sudo user to default to)")
    try:
        facts = discover_gce(read_gce_metadata)
        dns = opts["dns_name"]
        pkg = None
        S = TeamUpStep.PREFLIGHT
        if wheel is None:
            import importlib.metadata as im

            try:
                ver = im.version("eyvan")
            except im.PackageNotFoundError as exc:
                raise TeamUpError(S, "cannot tell which Eyvan version is running; pass --wheel PATH") from exc
            if "+" in ver:
                msg = f"this Eyvan is a local build ({ver}) that no package index has; pass --wheel PATH to install it"
                raise TeamUpError(S, msg)
            pkg = f"eyvan=={ver}"
        addr = resolve_address(opts["address"], facts)
        dns_val = dns.strip().lower() if dns else None
        spec = TeamUpSpec(addr, resolved_admin, pkg, wheel, opts["port"], dns_val, tuple(opts["source_ranges"]))
        installer = TeamUpInstaller(spec, facts=facts, root=filesystem_root)
        out: dict[str, tp.Any] | TeamUpResult = installer.plan() if dry_run else installer.up()
    except (ValueError, TeamUpError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        emit_json(out.as_document() if isinstance(out, TeamUpResult) else out)
    elif isinstance(out, TeamUpResult):
        emit_lines(out.render_lines())
    else:
        url = out["spec"]["public_url"]
        env_items = out["environment"].items()
        sections = (
            (f"eyvan team up would install a team plane at {url} and changes nothing now.",),
            ("Steps:", *(f"  {i:2}. {s}" for i, s in enumerate(out["steps"], start=1))),
            (f"{TEAM_ENVIRONMENT_PATH} (secrets redacted):", *(f"  {k}={v}" for k, v in env_items)),
            (f"{_head().PLATFORM_CONFIG_PATH}:", *(f"  {ln}" for ln in out["platform_yaml"].splitlines())),
            ("Firewall (printed after install, never run):", *(f"  {c}" for c in out["firewall_commands"])),
            (f"{TEAM_BOOTSTRAP_PATH}:", out["script"]),
        )
        emit_lines("\n\n".join("\n".join(b) for b in sections).split("\n"))


def register_team_up_commands(group: click.Group) -> None:
    """Attach ``eyvan team`` to the CLI root."""
    from eyvan.sdk.commands.team import team_calendar

    team_group.add_command(team_calendar)
    group.add_command(team_group)


__all__ = (
    "TEAM_ENVIRONMENT_PATH",
    "TEAM_PLANE_PORT",
    "TEAM_SERVICE_NAME",
    "GceFacts",
    "TeamPlaneSecrets",
    "TeamUpError",
    "TeamUpInstaller",
    "TeamUpResult",
    "TeamUpSpec",
    "TeamUpStep",
    "discover_gce",
    "merged_platform_yaml",
    "plane_environment",
    "probe_health",
    "read_gce_metadata",
    "register_team_up_commands",
    "render_team_bootstrap_script",
    "resolve_address",
    "run_host_command",
)
