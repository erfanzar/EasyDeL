# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Installer, daemon lifecycle, RAM-backed pools, and policy-filtered TCP bridge for Kiri."""

from __future__ import annotations

import argparse
import atexit
import collections.abc
import concurrent.futures
import dataclasses
import hashlib
import hmac
import io
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import typing as tp
import urllib.parse
import urllib.request

from .runtime import (
    SANDBOX_TOKEN_HEADER,
    EngineSocketClient,
    KiriDaemonBudget,
    SandboxInfraError,
    _terminate_process_groups,
)

KIRI_GITHUB_REPO = "libracoder/kiri"
KIRI_RELEASES_API = f"https://api.github.com/repos/{KIRI_GITHUB_REPO}/releases"
DEFAULT_KIRI_VERSION = "v0.2.1"

PINNED_KIRI_SHA256: dict[str, dict[str, str]] = {
    "v0.2.1": {
        "kiri-lite_0.2.1_amd64.deb": "5e7b1f6d8239aa590b314fd2ccc8f1472ba1427f414b35efa86ccedd6a6571b2",
        "kiri-lite_0.2.1_arm64.deb": "76fe00facf4d61aefe90fbb0e44774942b1507e810c4e7b47ea34fddafe0193d",
        "Kiri-0.2.1-x86_64.tar.gz": "332d313ba59b2939b0bc76a9b55ac30f683537a34e6a652565c7c39f84b42209",
        "Kiri-0.2.1-arm64.tar.gz": "7be1c28b08f2e74ac2ef4f8972a3da951f89a4e35f10a461dcecb0fad9b94af2",
    }
}

_KIRI_BOOT_LOCK = threading.Lock()
_MISSING_KIRI_MESSAGE = (
    "No `kiri` binary was found and automatic installation is disabled. Install it explicitly with "
    "`easydel setup kiri` (or `easydel-install-kiri`), pass `kiri_bin=`, or pass `auto_install=True` to "
    f"download the pinned, SHA256-verified {DEFAULT_KIRI_VERSION} release."
)
_MIN_BRIDGE_TOKEN_CHARS = 16
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_KIRI_VERSION_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_MAX_RELEASE_METADATA_BYTES = 4 * 1024 * 1024
_MAX_KIRI_ARCHIVE_BYTES = 256 * 1024 * 1024
_BLOCKED_DOWNLOAD_HOSTNAMES = frozenset(
    {"localhost", "metadata", "metadata.google.internal", "metadata.goog", "instance-data"}
)
_BLOCKED_DOWNLOAD_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".arpa", ".home", ".lan", ".metadata.goog")


def validate_kiri_repo(repo: str) -> str:
    """Validate that ``repo`` is a strict ``owner/name`` GitHub repository slug."""
    if not isinstance(repo, str) or not _GITHUB_REPO_RE.fullmatch(repo):
        raise ValueError(
            f"Invalid GitHub repository slug {repo!r}: expected 'owner/name' matching "
            "'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$'."
        )
    owner, name = repo.split("/", 1)
    if owner in {".", ".."} or name in {".", ".."}:
        raise ValueError(f"Invalid GitHub repository slug {repo!r}: components must not be '.' or '..'.")
    return repo


def validate_kiri_version(version: str) -> str:
    """Validate and resolve a Kiri release tag (``""`` / ``"latest"`` -> :data:`DEFAULT_KIRI_VERSION`)."""
    if not isinstance(version, str):
        raise ValueError(f"Invalid Kiri release version {version!r}: expected a string.")
    resolved = DEFAULT_KIRI_VERSION if version in ("", "latest") else version
    if not _KIRI_VERSION_RE.fullmatch(resolved) or resolved in {".", ".."}:
        raise ValueError(
            f"Invalid Kiri release version {version!r}: expected a tag matching '^[A-Za-z0-9._+-]+$' (not '.' or '..')."
        )
    return resolved


def validate_kiri_download_url(url: str) -> str:
    """Validate that a Kiri release download URL uses HTTPS on port 443 and targets a public domain."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"Invalid Kiri download URL: {url!r}.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in url):
        raise ValueError(f"Invalid Kiri download URL (control or whitespace characters): {url!r}.")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS Kiri download URL: {url!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Refusing Kiri download URL with embedded credentials: {url!r}.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in Kiri download URL {url!r}: {exc}") from exc
    if port is not None and port != 443:
        raise ValueError(f"Refusing Kiri download URL with non-443 port {port}: {url!r}.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        raise ValueError(f"Refusing Kiri download URL with invalid hostname: {url!r}.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError(f"Refusing IP-literal Kiri download URL: {url!r}.")
    if host in _BLOCKED_DOWNLOAD_HOSTNAMES or host.endswith(_BLOCKED_DOWNLOAD_HOST_SUFFIXES):
        raise ValueError(f"Refusing local/internal/metadata Kiri download URL: {url!r}.")
    tld = host.rsplit(".", 1)[-1]
    if not (tld.isalpha() or (tld.startswith("xn--") and len(tld) > 4)):
        raise ValueError(f"Refusing Kiri download URL with non-domain host: {url!r}.")
    return url


def _read_bounded(resp: tp.Any, max_bytes: int, *, label: str) -> bytes:
    """Read up to ``max_bytes`` from an HTTP response, raising on oversized payloads."""
    chunks: list[bytes] = []
    total = 0
    try:
        while chunk := resp.read(min(65536, max_bytes - total + 1)):
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"{label} exceeds maximum allowed size of {max_bytes} bytes.")
            chunks.append(chunk)
    except TypeError:
        if chunks:
            raise
        data = resp.read()
        if len(data) > max_bytes:
            raise RuntimeError(f"{label} exceeds maximum allowed size of {max_bytes} bytes.") from None
        return data
    return b"".join(chunks)


def _kiri_releases_api(repo: str = KIRI_GITHUB_REPO) -> str:
    validated = validate_kiri_repo(repo)
    return KIRI_RELEASES_API if validated == KIRI_GITHUB_REPO else f"https://api.github.com/repos/{validated}/releases"


def _normalize_arch(machine: str | None = None) -> tuple[str, str]:
    raw = (machine or platform.machine()).lower()
    if raw in {"x86_64", "amd64"}:
        return "x86_64", "amd64"
    if raw in {"aarch64", "arm64"}:
        return "arm64", "arm64"
    raise RuntimeError(f"Unsupported architecture for Kiri binary release: {raw!r}")


def _extract_ar_data_tar(deb_bytes: bytes) -> bytes:
    """Extract the ``data.tar*`` member from a Debian ``.deb`` ``ar`` archive in pure Python."""
    if not deb_bytes.startswith(b"!<arch>\n"):
        raise RuntimeError("Invalid .deb archive header.")
    pos, n = 8, len(deb_bytes)
    while pos + 60 <= n:
        header = deb_bytes[pos : pos + 60]
        if header[58:60] != b"`\n":
            raise RuntimeError("Invalid .deb ar member header trailer.")
        pos += 60
        name = header[:16].decode("ascii", errors="replace").strip().rstrip("/")
        size_str = header[48:58].decode("ascii", errors="replace").strip()
        try:
            size = int(size_str)
        except ValueError as exc:
            raise RuntimeError(f"Invalid .deb ar member size: {size_str!r}") from exc
        if size < 0 or size > n - pos:
            raise RuntimeError(f"Invalid or truncated .deb ar member {name!r} (size={size}, remaining={n - pos}).")
        member_data = deb_bytes[pos : pos + size]
        pos += size + (size % 2)
        if name.startswith("data.tar"):
            return member_data
    raise RuntimeError("No data.tar member found in .deb archive.")


def resolve_kiri_asset_url(
    *,
    version: str = DEFAULT_KIRI_VERSION,
    repo: str = KIRI_GITHUB_REPO,
    machine: str | None = None,
    system: str | None = None,
    timeout: float = 20.0,
    expected_sha256: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve ``(tag_name, asset_name, download_url, sha256_hex)`` for a release from ``repo``.

    Only digests in :data:`PINNED_KIRI_SHA256` are trusted automatically; any other tag requires
    an explicit 64-hex ``expected_sha256`` (API-reported digests are never trusted).
    """
    releases_api = _kiri_releases_api(repo)
    resolved_ver = validate_kiri_version(version)
    arch_tar, arch_deb = _normalize_arch(machine)
    sys_name = (system or platform.system()).lower()
    req = urllib.request.Request(
        f"{releases_api}/tags/{resolved_ver}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "easydel-kiri-installer"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(
            _read_bounded(resp, _MAX_RELEASE_METADATA_BYTES, label="GitHub release metadata").decode("utf-8")
        )

    tag = str(payload.get("tag_name") or resolved_ver)
    assets = payload.get("assets", [])
    pinned_for_tag = PINNED_KIRI_SHA256.get(tag, {})

    def _pick_digest(name: str) -> str:
        expected = expected_sha256.strip().lower() if expected_sha256 else None
        pinned = pinned_for_tag.get(name)
        if pinned is not None:
            if expected is not None and expected != pinned.lower():
                raise RuntimeError(f"expected_sha256 for {name!r} contradicts the pinned digest of {tag!r}.")
            return pinned
        if expected is None:
            raise RuntimeError(
                f"{tag!r} has no pinned SHA256 for {name!r}; pinned tags are {sorted(PINNED_KIRI_SHA256)}. "
                "Pass the asset's expected SHA256 explicitly (expected_sha256= / --sha256) to install it."
            )
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise RuntimeError("expected_sha256 must be 64 hexadecimal characters.")
        return expected

    patterns = ([("kiri-lite_", f"_{arch_deb}.deb")] if sys_name == "linux" else []) + [("Kiri-", f"-{arch_tar}.tar.gz")]
    for prefix, suffix in patterns:
        for asset in assets:
            name = str(asset.get("name", ""))
            url = str(asset.get("browser_download_url", ""))
            if name.startswith(prefix) and name.endswith(suffix) and url:
                validate_kiri_download_url(url)
                return tag, name, url, _pick_digest(name)

    raise RuntimeError(f"No Kiri binary release found for {sys_name}/{arch_tar} in {tag!r}.")


def _extract_kiri_binary_from_tar(tar_stream: bytes, target_bin: str) -> str:
    target_dir = os.path.dirname(os.path.abspath(target_bin)) or "."
    os.makedirs(target_dir, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_stream), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or os.path.basename(member.name) != "kiri":
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=target_dir, prefix=".kiri.tmp.", delete=False) as out_f:
                    tmp_path = out_f.name
                    shutil.copyfileobj(extracted, out_f)
                os.chmod(tmp_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
                os.replace(tmp_path, target_bin)
                tmp_path = None
                return target_bin
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
    raise RuntimeError("Kiri release archive did not contain a `kiri` binary.")


def install_kiri(
    *,
    version: str = DEFAULT_KIRI_VERSION,
    repo: str = KIRI_GITHUB_REPO,
    install_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    start_daemon: bool = False,
    timeout: float = 60.0,
    expected_sha256: str | None = None,
) -> str:
    """Download, SHA256-verify, and install ``kiri`` into ``install_dir`` (default ``~/.local/bin``)."""
    validate_kiri_repo(repo)
    resolved_version = validate_kiri_version(version)
    existing = shutil.which("kiri")
    if existing and not force:
        if start_daemon:
            ensure_kiri_daemon(kiri_bin=existing, persist=True)
        return existing

    target_dir = os.path.expanduser(os.fspath(install_dir) if install_dir is not None else "~/.local/bin")
    os.makedirs(target_dir, exist_ok=True)
    target_bin = os.path.join(target_dir, "kiri")
    if os.path.exists(target_bin) and not force:
        if start_daemon:
            ensure_kiri_daemon(kiri_bin=target_bin, persist=True)
        return target_bin

    _tag, asset_name, url, expected_sha256 = resolve_kiri_asset_url(
        repo=repo, version=resolved_version, timeout=min(timeout, 20.0), expected_sha256=expected_sha256
    )
    validate_kiri_download_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "easydel-kiri-installer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        archive_bytes = _read_bounded(resp, _MAX_KIRI_ARCHIVE_BYTES, label=f"Kiri release asset {asset_name!r}")

    actual_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    if actual_sha256.lower() != expected_sha256.lower():
        raise RuntimeError(f"SHA256 mismatch for {asset_name}: expected {expected_sha256}, got {actual_sha256}.")

    tar_bytes = _extract_ar_data_tar(archive_bytes) if asset_name.endswith(".deb") else archive_bytes
    installed_path = _extract_kiri_binary_from_tar(tar_bytes, target_bin)
    if start_daemon:
        ensure_kiri_daemon(kiri_bin=installed_path, persist=True)
    return installed_path


# ---------------------------------------------------------------------------
# Owned-daemon registry
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _OwnedDaemon:
    uri: str
    proc: subprocess.Popen
    pgid: int


_OWNED_DAEMONS: dict[str, _OwnedDaemon] = {}
_ENDPOINT_BUDGETS: dict[str, KiriDaemonBudget] = {}
_REGISTRY_LOCK = threading.RLock()


def _normalize_ip_str(raw: str) -> str:
    try:
        return str(ipaddress.ip_address(raw))
    except ValueError:
        return raw


def owned_kiri_daemons() -> list[str]:
    """Return ``unix://`` endpoints of daemons this process started and still owns."""
    with _REGISTRY_LOCK:
        return list(_OWNED_DAEMONS)


def kiri_daemon_budget(endpoint: str) -> KiriDaemonBudget | None:
    """Return the resource budget registered for ``endpoint`` by this process, if any."""
    with _REGISTRY_LOCK:
        return _ENDPOINT_BUDGETS.get(endpoint)


def _close_tcp_bridges(bridge_keys: collections.abc.Iterable[tuple[str, int]]) -> list[tuple[str, int]]:
    closed_keys: list[tuple[str, int]] = []
    bridges: list[_Bridge] = []
    with _REGISTRY_LOCK:
        for raw_host, port in bridge_keys:
            key = (_normalize_ip_str(raw_host), int(port))
            bridge = _TCP_BRIDGES.pop(key, None) or (
                _TCP_BRIDGES.pop((raw_host, int(port)), None) if (raw_host, int(port)) != key else None
            )
            if bridge is not None:
                _ENDPOINT_BUDGETS.pop(bridge.endpoint, None)
                bridges.append(bridge)
                closed_keys.append(key)
    for bridge in bridges:
        bridge.close()
    return closed_keys


def shutdown_kiri_daemons(endpoints: list[str] | tuple[str, ...] | None = None, *, grace: float = 2.0) -> list[str]:
    """Stop owned Kiri daemons (and their TCP bridges); never signals external or persistent daemons."""
    with _REGISTRY_LOCK:
        wanted = None if endpoints is None else set(endpoints)
        targets = [d for uri, d in _OWNED_DAEMONS.items() if wanted is None or uri in wanted]
        for d in targets:
            _OWNED_DAEMONS.pop(d.uri, None)
            _ENDPOINT_BUDGETS.pop(d.uri, None)
        stopped_paths = {d.uri.removeprefix("unix://") for d in targets}
        bridges = [(k, b) for k, b in _TCP_BRIDGES.items() if wanted is None or b.sock_path in stopped_paths]
        for key, b in bridges:
            _TCP_BRIDGES.pop(key, None)
            _ENDPOINT_BUDGETS.pop(b.endpoint, None)
    for _key, b in bridges:
        b.close()
    _terminate_process_groups([d.pgid for d in targets if d.proc.poll() is None], grace=grace)
    for d in targets:
        try:
            d.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
    return [d.uri for d in targets]


atexit.register(shutdown_kiri_daemons)


def _resolve_kiri_exe(kiri_bin: str | None, auto_install: bool) -> str:
    if exe := (kiri_bin or shutil.which("kiri")):
        return exe
    local_kiri = os.path.expanduser("~/.local/bin/kiri")
    if os.path.exists(local_kiri):
        return local_kiri
    if auto_install:
        return install_kiri()
    raise SandboxInfraError(_MISSING_KIRI_MESSAGE)


def _socket_candidates(data_dir: str | os.PathLike[str] | None) -> tuple[str | None, str | None, list[str]]:
    if data_dir is not None:
        base_home = os.path.abspath(os.path.expanduser(os.fspath(data_dir)))
        kiri_data = os.path.join(base_home, ".kiri")
        return base_home, kiri_data, [os.path.join(kiri_data, "run", "docker.sock")]
    return (
        None,
        None,
        ["/dev/shm/kiri/.kiri/run/docker.sock", os.path.expanduser("~/.kiri/run/docker.sock"), "/run/kiri/docker.sock"],
    )


def _ping_any(candidates: list[str]) -> str | None:
    for sock_path in candidates:
        if os.path.exists(sock_path) and EngineSocketClient(uri := f"unix://{sock_path}").ping():
            return uri
    return None


def _check_storage_budget(path: str, tmpfs_mb: int) -> None:
    probe = path
    while not os.path.exists(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    if free < int(tmpfs_mb) * 1024 * 1024:
        raise SandboxInfraError(
            f"Kiri daemon storage budget is {tmpfs_mb} MiB but only {free // (1024 * 1024)} MiB is free under "
            f"{probe!r}; lower KiriDaemonBudget.tmpfs_mb, start fewer daemons, or free space."
        )


def _register_daemon(
    uri: str, proc: subprocess.Popen, budget: KiriDaemonBudget | None, persist: bool
) -> tuple[str, bool]:
    with _REGISTRY_LOCK:
        if not persist:
            _OWNED_DAEMONS[uri] = _OwnedDaemon(uri=uri, proc=proc, pgid=proc.pid)
        if budget is not None:
            _ENDPOINT_BUDGETS[uri] = budget
    return uri, not persist


def _ensure_daemon(
    *,
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    data_dir: str | os.PathLike[str] | None = None,
    budget: KiriDaemonBudget | None = None,
    persist: bool = False,
) -> tuple[str, bool]:
    """Return ``(uri, started)`` where ``started`` is ``True`` when this call booted an owned daemon."""
    base_home, kiri_data, candidates = _socket_candidates(data_dir)
    if (uri := _ping_any(candidates)) is not None:
        return uri, False

    with _KIRI_BOOT_LOCK:
        if (uri := _ping_any(candidates)) is not None:
            return uri, False
        exe = _resolve_kiri_exe(kiri_bin, auto_install)
        if budget is not None and budget.tmpfs_mb > 0:
            _check_storage_budget(base_home or os.path.expanduser("~"), budget.tmpfs_mb)

        daemon_env = dict(os.environ)
        if base_home is not None and kiri_data is not None:
            os.makedirs(os.path.join(kiri_data, "run"), exist_ok=True)
            daemon_env["HOME"] = base_home
            daemon_env["KIRI_DATA_DIR"] = kiri_data

        proc = subprocess.Popen(
            [exe, "daemon"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=daemon_env,
            start_new_session=True,
        )

        def _cleanup_proc() -> None:
            if isinstance(pid := getattr(proc, "pid", None), int):
                _terminate_process_groups([pid])
                if callable(wait_fn := getattr(proc, "wait", None)):
                    try:
                        wait_fn(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass

        registered = False
        try:
            deadline = time.monotonic() + max(1.0, float(wait_seconds))
            poll_fn = getattr(proc, "poll", None)
            while time.monotonic() < deadline:
                if (uri := _ping_any(candidates)) is not None:
                    registered = True
                    return _register_daemon(uri, proc, budget, persist)
                if callable(poll_fn) and (rc := poll_fn()) is not None:
                    if (uri := _ping_any(candidates)) is not None:
                        registered = True
                        return _register_daemon(uri, proc, budget, persist)
                    raise SandboxInfraError(
                        f"Kiri daemon {exe!r} exited prematurely with status {rc} before answering /_ping."
                    )
                time.sleep(0.1)
        except BaseException:
            if not registered:
                _cleanup_proc()
            raise
        _cleanup_proc()
    raise SandboxInfraError(f"Kiri daemon {exe!r} did not answer /_ping within {wait_seconds}s (tried {candidates}).")


def ensure_kiri_daemon(
    *,
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    data_dir: str | os.PathLike[str] | None = None,
    budget: KiriDaemonBudget | None = None,
    persist: bool = False,
) -> str:
    """Ensure a Kiri daemon is running and return its ``unix://`` socket URI."""
    return _ensure_daemon(
        kiri_bin=kiri_bin,
        auto_install=auto_install,
        wait_seconds=wait_seconds,
        data_dir=data_dir,
        budget=budget,
        persist=persist,
    )[0]


def parse_shm_endpoint_spec(spec: str) -> tuple[str, int] | None:
    """Parse ``"shm"``, ``"shm:N"``, or ``"pod-shm:N"`` into ``(scope, count)``."""
    raw = spec.strip().lower()
    for prefixes, scope, default in ((("shm", "local-shm"), "local", 4), (("pod-shm",), "pod", 8)):
        if raw in prefixes:
            return (scope, default)
        for p in prefixes:
            if raw.startswith(p + ":"):
                return (scope, max(1, int(raw.split(":", 1)[1])))
    return None


def _detect_private_ip() -> str:
    """Return this host's primary non-loopback IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            if (ip := probe.getsockname()[0]) and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        if (resolved := socket.gethostbyname(socket.gethostname())) and not resolved.startswith("127."):
            return resolved
    except OSError:
        pass
    return "127.0.0.1"


# ---------------------------------------------------------------------------
# Authenticated, policy-filtered TCP -> Unix bridge
# ---------------------------------------------------------------------------

_MAX_BRIDGE_HEAD_BYTES = 64 * 1024
_MAX_BRIDGE_BODY_BYTES = 256 * 1024 * 1024
_BRIDGE_REQUEST_TIMEOUT_S = 30.0
_API_VERSION_RE = re.compile(r"^/v\d+(?:\.\d+)*(?=/)")
_EXEC_CREATE_RE = re.compile(r"/containers/[^/]+/exec")
_DENIED_API_PREFIXES = ("/plugins", "/swarm", "/services", "/secrets", "/configs", "/nodes", "/session", "/build")
_BRIDGE_ALLOWED_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GET", re.compile(r"^/_ping$")),
    ("HEAD", re.compile(r"^/_ping$")),
    ("GET", re.compile(r"^/version$")),
    ("GET", re.compile(r"^/images/.+/json$")),
    ("POST", re.compile(r"^/images/create$")),
    ("POST", re.compile(r"^/containers/create$")),
    ("GET", re.compile(r"^/containers/[^/]+/json$")),
    ("POST", re.compile(r"^/containers/[^/]+/(?:start|stop|kill|wait|exec)$")),
    ("GET", re.compile(r"^/containers/[^/]+/archive$")),
    ("HEAD", re.compile(r"^/containers/[^/]+/archive$")),
    ("PUT", re.compile(r"^/containers/[^/]+/archive$")),
    ("DELETE", re.compile(r"^/containers/[^/]+$")),
    ("POST", re.compile(r"^/exec/[^/]+/start$")),
    ("GET", re.compile(r"^/exec/[^/]+/json$")),
    ("POST", re.compile(r"^/volumes/create$")),
    ("DELETE", re.compile(r"^/volumes/[^/]+$")),
)
_HOST_NAMESPACE_KEYS = ("NetworkMode", "PidMode", "IpcMode", "UTSMode", "UsernsMode", "CgroupnsMode")
_HOP_HEADERS = ("connection", "keep-alive", "proxy-connection")
_ALLOWED_MOUNT_TYPES = ("volume", "tmpfs")
_LOCAL_VOLUME_DRIVERS = ("", "local")
_ALLOWED_SECURITY_OPTS = frozenset({"no-new-privileges", "no-new-privileges=true", "no-new-privileges:true"})
_PATH_SAFE_CHARS = "/:@!$&'()*+,;=-._~"
_HEADER_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_BUDGET_HOST_KEYS = ("Memory", "MemorySwap", "NanoCpus", "PidsLimit", "ShmSize", "Tmpfs", "Mounts")
_FORBIDDEN_HOST_FIELDS = (
    ("privileged", "Privileged"),
    ("binds", "Binds (host bind mounts)"),
    ("volumesfrom", "VolumesFrom"),
    ("capadd", "CapAdd"),
    ("cgroupparent", "CgroupParent"),
    ("sysctls", "Sysctls"),
    ("groupadd", "GroupAdd"),
)


def _has_control_chars(text: str, *, allow_tab: bool) -> bool:
    for ch in text:
        code = ord(ch)
        if code == 0x7F or (code < 0x20 and not (allow_tab and ch == "\t")) or (not allow_tab and ch == " "):
            return True
    return False


class _BridgePolicyError(ValueError):
    """A bridged request is refused by the sandbox policy."""


def _reject_duplicate_keys(pairs: list[tuple[str, tp.Any]]) -> dict[str, tp.Any]:
    out: dict[str, tp.Any] = {}
    for key, value in pairs:
        if key in out:
            raise _BridgePolicyError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_json_constant(token: str) -> tp.NoReturn:
    raise _BridgePolicyError(f"non-standard JSON constant {token!r} is not allowed")


def _casefold_keys(value: tp.Any) -> tp.Any:
    """Recursively case-fold object keys, refusing case-insensitive collisions."""
    if isinstance(value, dict):
        folded: dict[str, tp.Any] = {}
        for key, item in value.items():
            fkey = key.casefold()
            if fkey in folded:
                raise _BridgePolicyError(f"JSON keys collide case-insensitively: {key!r}")
            folded[fkey] = _casefold_keys(item)
        return folded
    if isinstance(value, list):
        return [_casefold_keys(item) for item in value]
    return value


def _normalize_bridge_target(target: str) -> tuple[str, str]:
    """Return ``(policy_path, forwarded_target)`` for a validated origin-form request target."""
    if not target.startswith("/") or target.startswith("//"):
        raise _BridgePolicyError("request target must be an origin-form path starting with a single '/'")
    if "#" in target:
        raise _BridgePolicyError("request target must not carry a fragment")
    raw_path, sep, query = target.partition("?")
    try:
        raw_segments = [urllib.parse.unquote(seg, errors="strict") for seg in raw_path.split("/") if seg]
    except UnicodeDecodeError as exc:
        raise _BridgePolicyError("request path is not valid percent-encoded UTF-8") from exc
    decoded = "/".join(raw_segments)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded):
        raise _BridgePolicyError("request path contains control characters")
    segments = [seg for seg in decoded.split("/") if seg]
    if any(seg in (".", "..") for seg in segments):
        raise _BridgePolicyError("request path must not contain '.' or '..' segments")
    segment_safe = _PATH_SAFE_CHARS.replace("/", "")
    forwarded = "/" + "/".join(urllib.parse.quote(seg, safe=segment_safe) for seg in raw_segments)
    return "/" + "/".join(segments), forwarded + (sep + query if sep else "")


def _container_create_violations(spec: dict) -> list[str]:
    host_config = spec.get("hostconfig") or {}
    if not isinstance(host_config, dict):
        return ["HostConfig must be an object"]
    root = {k: v for k, v in spec.items() if k != "hostconfig"}
    return [f"{v} (at the body root)" for v in _host_config_violations(root)] + _host_config_violations(host_config)


def _host_config_violations(host_config: dict) -> list[str]:
    found = [label for key, label in _FORBIDDEN_HOST_FIELDS if host_config.get(key)]
    if str(host_config.get("volumedriver") or "").lower() not in _LOCAL_VOLUME_DRIVERS:
        found.append("VolumeDriver (non-local volume driver)")
    tmpfs = host_config.get("tmpfs")
    if tmpfs is not None and not isinstance(tmpfs, dict):
        found.append("Tmpfs must be an object")
    mounts = host_config.get("mounts")
    if mounts is not None and not isinstance(mounts, list):
        found.append("Mounts must be a list")
        mounts = []
    for mount in mounts or []:
        if not isinstance(mount, dict) or str(mount.get("type", "")).lower() not in _ALLOWED_MOUNT_TYPES:
            found.append("Mounts (only volume and tmpfs mounts are allowed)")
            break
        if mount.get("bindoptions"):
            found.append("Mounts (BindOptions)")
            break
        options = mount.get("volumeoptions")
        if options is not None and (not isinstance(options, dict) or options.get("driverconfig")):
            found.append("Mounts (volume DriverConfig)")
            break
        tmpfs_options = mount.get("tmpfsoptions")
        if tmpfs_options is not None and not isinstance(tmpfs_options, dict):
            found.append("Mounts (TmpfsOptions must be an object)")
            break
    if host_config.get("devices") or host_config.get("devicerequests") or host_config.get("devicecgrouprules"):
        found.append("Devices")
    for key in _HOST_NAMESPACE_KEYS:
        value = str(host_config.get(key.casefold()) or "").lower()
        if value == "host" or value.startswith("container:"):
            found.append(f"{key}={value}")
    sec_opts = host_config.get("securityopt")
    if sec_opts is not None:
        if not isinstance(sec_opts, list):
            found.append("SecurityOpt must be a list")
        elif any(not isinstance(opt, str) or opt.strip().lower() not in _ALLOWED_SECURITY_OPTS for opt in sec_opts):
            found.append("SecurityOpt (only no-new-privileges is allowed)")
    for key, label in (("maskedpaths", "MaskedPaths"), ("readonlypaths", "ReadonlyPaths")):
        if key in host_config and host_config[key] is not None:
            found.append(label)
    return found


def _volume_create_violations(spec: dict) -> list[str]:
    found: list[str] = []
    if str(spec.get("driver") or "").lower() not in _LOCAL_VOLUME_DRIVERS:
        found.append("non-local Driver")
    if spec.get("driveropts"):
        found.append("DriverOpts")
    return found


def _clamp_create_spec(spec: dict[str, tp.Any], budget: KiriDaemonBudget) -> None:
    """Clamp container-create limits to ``budget`` under canonical ``HostConfig`` keys."""
    folded_limits = {k.casefold(): k for k in _BUDGET_HOST_KEYS}
    hc_key = next((k for k in spec if k.casefold() == "hostconfig"), "HostConfig")
    host_config = dict(spec.get(hc_key) or {})
    for key in list(host_config):
        if (canon := folded_limits.get(key.casefold())) is not None and key != canon:
            host_config[canon] = host_config.pop(key)
    try:
        host_config = budget.clamp_host_config(host_config)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _BridgePolicyError(f"container create refused: invalid resource limit ({exc})") from exc
    for key in list(spec):
        if key.casefold() in folded_limits:
            del spec[key]
    spec[hc_key] = host_config


def _bridge_policy_check(
    method: str, target: str, body: bytes, budget: KiriDaemonBudget | None = None
) -> tuple[str, bytes]:
    """Validate and normalize one bridged request, clamping container creates to ``budget``."""
    if not method.isalpha() or method != method.upper():
        raise _BridgePolicyError("request method must be an upper-case token")
    path, forwarded = _normalize_bridge_target(target)
    path = _API_VERSION_RE.sub("", path, count=1)
    if any(path == p or path.startswith(p + "/") for p in _DENIED_API_PREFIXES):
        raise _BridgePolicyError(f"{path} is not available through the sandbox bridge")
    if not any(m == method and pat.fullmatch(path) for m, pat in _BRIDGE_ALLOWED_ROUTES):
        raise _BridgePolicyError(f"{method} {path} is not available through the sandbox bridge")
    if method != "POST":
        return forwarded, body
    kind = (
        "container"
        if path == "/containers/create"
        else ("volume" if path == "/volumes/create" else ("exec" if _EXEC_CREATE_RE.fullmatch(path) else None))
    )
    if kind is None:
        return forwarded, body
    try:
        spec = (
            json.loads(
                body.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_json_constant
            )
            if body
            else {}
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _BridgePolicyError("request body must be valid JSON") from exc
    if not isinstance(spec, dict):
        raise _BridgePolicyError("request body must be a JSON object")
    folded = _casefold_keys(spec)
    if kind == "container":
        if found := _container_create_violations(folded):
            raise _BridgePolicyError("container create refused: " + ", ".join(found))
        if budget is not None:
            _clamp_create_spec(spec, budget)
            return forwarded, json.dumps(spec).encode("utf-8")
    elif kind == "volume":
        if found := _volume_create_violations(folded):
            raise _BridgePolicyError("volume create refused: " + ", ".join(found))
    elif folded.get("privileged"):
        raise _BridgePolicyError("privileged exec refused")
    return forwarded, (json.dumps(spec).encode("utf-8") if body else body)


class _BridgeRejected(Exception):
    def __init__(self, status: int, reason: str, message: str):
        super().__init__(message)
        self.status, self.reason, self.message = status, reason, message


def _send_http_error(conn: socket.socket, status: int, reason: str, message: str) -> None:
    body = json.dumps({"message": message}).encode("utf-8")
    head = (
        f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii")
    try:
        conn.sendall(head + body)
    except OSError:
        pass


def _read_bridge_request(conn: socket.socket) -> tuple[str, str, str, list[tuple[str, str]], bytes]:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        if len(buf) > _MAX_BRIDGE_HEAD_BYTES:
            raise _BridgeRejected(431, "Request Header Fields Too Large", "request head too large")
        if not (chunk := conn.recv(65536)):
            raise _BridgeRejected(400, "Bad Request", "incomplete request head")
        buf += chunk
    head, _, rest = bytes(buf).partition(b"\r\n\r\n")
    if b"\r" in head.replace(b"\r\n", b"") or b"\n" in head.replace(b"\r\n", b""):
        raise _BridgeRejected(400, "Bad Request", "bare CR or LF in request head")
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise _BridgeRejected(400, "Bad Request", "malformed request line")
    method, target, version = parts
    if _has_control_chars(target, allow_tab=False):
        raise _BridgeRejected(400, "Bad Request", "control characters in request target")
    headers: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for line in lines[1:]:
        if ":" not in line:
            raise _BridgeRejected(400, "Bad Request", "malformed header line")
        key, value = line.split(":", 1)
        if not _HEADER_TOKEN_RE.fullmatch(key):
            raise _BridgeRejected(400, "Bad Request", "header name is not an RFC 7230 token")
        value = value.strip(" \t")
        if _has_control_chars(value, allow_tab=True):
            raise _BridgeRejected(400, "Bad Request", f"control characters in {key} header")
        lowered = key.lower()
        if lowered in seen and lowered in ("content-length", SANDBOX_TOKEN_HEADER.lower()):
            raise _BridgeRejected(400, "Bad Request", f"duplicate {key} header")
        seen[lowered] = value
        headers.append((key, value))
    if "transfer-encoding" in seen:
        raise _BridgeRejected(411, "Length Required", "chunked request bodies are not accepted by the bridge")
    try:
        length = int(seen.get("content-length", "0"))
    except ValueError as exc:
        raise _BridgeRejected(400, "Bad Request", "invalid Content-Length") from exc
    if length < 0:
        raise _BridgeRejected(400, "Bad Request", "invalid Content-Length")
    if length > _MAX_BRIDGE_BODY_BYTES:
        raise _BridgeRejected(413, "Payload Too Large", "request body too large")
    body = bytearray(rest)
    while len(body) < length:
        if not (chunk := conn.recv(min(65536, length - len(body)))):
            raise _BridgeRejected(400, "Bad Request", "incomplete request body")
        body += chunk
    return method, target, version, headers, bytes(body[:length])


def _shutdown_on_client_close(client: socket.socket, upstream: socket.socket) -> None:
    try:
        while client.recv(65536):
            pass
    except OSError:
        pass
    try:
        upstream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _handle_bridge_connection(client: socket.socket, sock_path: str, token: str | None) -> None:
    upstream: socket.socket | None = None
    try:
        client.settimeout(_BRIDGE_REQUEST_TIMEOUT_S)
        try:
            method, target, version, headers, body = _read_bridge_request(client)
            if token is not None:
                presented = next((v for k, v in headers if k.lower() == SANDBOX_TOKEN_HEADER.lower()), None)
                if presented is None or not hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8")):
                    raise _BridgeRejected(401, "Unauthorized", f"missing or invalid {SANDBOX_TOKEN_HEADER}")
            try:
                target, body = _bridge_policy_check(method, target, body, kiri_daemon_budget(f"unix://{sock_path}"))
            except _BridgePolicyError as exc:
                raise _BridgeRejected(403, "Forbidden", str(exc)) from exc
        except _BridgeRejected as rej:
            _send_http_error(client, rej.status, rej.reason, rej.message)
            return
        dropped = (*_HOP_HEADERS, SANDBOX_TOKEN_HEADER.lower(), "content-length")
        forwarded = [
            f"{method} {target} {version}",
            *(f"{k}: {v}" for k, v in headers if k.lower() not in dropped),
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        try:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.settimeout(_BRIDGE_REQUEST_TIMEOUT_S)
            upstream.connect(sock_path)
            upstream.sendall(("\r\n".join(forwarded) + "\r\n\r\n").encode("latin-1") + body)
        except OSError as exc:
            _send_http_error(client, 502, "Bad Gateway", f"sandbox engine unreachable: {exc}")
            return
        upstream.settimeout(None)
        client.settimeout(None)
        threading.Thread(target=_shutdown_on_client_close, args=(client, upstream), daemon=True).start()
        while chunk := upstream.recv(65536):
            client.sendall(chunk)
    except OSError:
        pass
    finally:
        for s in (upstream, client):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass


def _peer_allowed(host: str, allowed: frozenset | None) -> bool:
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback if allowed is None else ip in allowed


@dataclasses.dataclass
class _Bridge:
    endpoint: str
    sock_path: str
    server: socket.socket
    token: str | None
    allowed: frozenset | None
    stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    def serve(self) -> None:
        while not self.stop.is_set():
            try:
                client, addr = self.server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            if not _peer_allowed(str(addr[0]), self.allowed):
                try:
                    client.close()
                except OSError:
                    pass
                continue
            threading.Thread(
                target=_handle_bridge_connection, args=(client, self.sock_path, self.token), daemon=True
            ).start()

    def is_alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def close(self) -> None:
        self.stop.set()
        try:
            self.server.close()
        except OSError:
            pass
        if self.thread is not None:
            self.thread.join(timeout=1.0)


_TCP_BRIDGES: dict[tuple[str, int], _Bridge] = {}


def _format_endpoint(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _start_unix_tcp_bridge(
    sock_path: str,
    bind_host: str = "127.0.0.1",
    port: int = 2375,
    *,
    token: str | None = None,
    allowed_peers: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Start an authenticated, policy-filtered TCP -> Unix bridge to ``sock_path``."""
    try:
        bind_ip = ipaddress.ip_address(bind_host)
    except ValueError as exc:
        raise ValueError(f"bind_host must be an IP literal, got {bind_host!r}.") from exc
    if token is not None and len(token) < _MIN_BRIDGE_TOKEN_CHARS:
        raise ValueError(f"Bridge token must be at least {_MIN_BRIDGE_TOKEN_CHARS} characters.")
    if not bind_ip.is_loopback:
        if not token:
            raise ValueError(
                f"Refusing to expose the sandbox engine on {bind_host} without a shared secret token; "
                "pass token=... (and the same token to SandboxPool/KiriRuntime)."
            )
        if not allowed_peers:
            raise ValueError(f"Refusing to expose the sandbox engine on {bind_host} without an allowed_peers list.")
    allowed = frozenset(ipaddress.ip_address(p) for p in allowed_peers) if allowed_peers else None
    norm_host = str(bind_ip)
    endpoint = _format_endpoint(norm_host, int(port))
    key = (norm_host, int(port))

    with _REGISTRY_LOCK:
        if (existing := _TCP_BRIDGES.get(key)) is not None:
            if existing.is_alive():
                if existing.sock_path != sock_path:
                    raise ValueError(f"{endpoint} already bridges {existing.sock_path!r}, not {sock_path!r}.")
                token_ok = (existing.token is None and token is None) or (
                    existing.token is not None
                    and token is not None
                    and hmac.compare_digest(existing.token.encode("utf-8"), token.encode("utf-8"))
                )
                if not token_ok:
                    raise ValueError(f"{endpoint} already has an active bridge with a different token.")
                if existing.allowed != allowed:
                    raise ValueError(f"{endpoint} already has an active bridge with a different allowed_peers policy.")
                return endpoint
            _TCP_BRIDGES.pop(key, None)
            _ENDPOINT_BUDGETS.pop(existing.endpoint, None)
            existing.close()

        srv = socket.socket(socket.AF_INET6 if bind_ip.version == 6 else socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((norm_host, int(port)))
            srv.listen(128)
        except OSError as exc:
            srv.close()
            raise SandboxInfraError(f"Failed to bind sandbox bridge on {norm_host}:{port}: {exc}") from exc
        srv.settimeout(0.25)
        bridge = _Bridge(endpoint=endpoint, sock_path=sock_path, server=srv, token=token, allowed=allowed)
        bridge.thread = threading.Thread(target=bridge.serve, name=f"kiri-tcp-bridge-{port}", daemon=True)
        bridge.thread.start()
        _TCP_BRIDGES[key] = bridge
        if (budget := _ENDPOINT_BUDGETS.get(f"unix://{sock_path}")) is not None:
            _ENDPOINT_BUDGETS[endpoint] = budget
    return endpoint


# ---------------------------------------------------------------------------
# RAM-backed pools
# ---------------------------------------------------------------------------


def _ensure_shm_pool(
    num_daemons: int = 4,
    *,
    data_dir: str | os.PathLike[str] = "/dev/shm/kiri",
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    budget: KiriDaemonBudget | None = None,
    persist: bool = False,
) -> tuple[list[str], list[str]]:
    count = max(1, int(num_daemons))
    root = os.path.abspath(os.path.expanduser(os.fspath(data_dir)))
    budget = budget if budget is not None else KiriDaemonBudget()
    vm_dirs = [root if count == 1 else os.path.join(root, f"vm-{idx}") for idx in range(count)]
    exe = (
        _resolve_kiri_exe(kiri_bin, auto_install)
        if any(_ping_any(_socket_candidates(d)[2]) is None for d in vm_dirs)
        else kiri_bin
    )

    results: list[tuple[str, bool]] = []
    errors: list[BaseException] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(count, 16)) as pool:
        futs = [
            pool.submit(
                _ensure_daemon,
                kiri_bin=exe,
                auto_install=False,
                wait_seconds=wait_seconds,
                data_dir=d,
                budget=budget,
                persist=persist,
            )
            for d in vm_dirs
        ]
        for fut in futs:
            try:
                results.append(fut.result())
            except BaseException as exc:
                errors.append(exc)
    started = [uri for uri, was_started in results if was_started]
    if errors:
        shutdown_kiri_daemons(started)
        raise errors[0]
    with _REGISTRY_LOCK:
        for uri, _ in results:
            _ENDPOINT_BUDGETS.setdefault(uri, budget)
    return [uri for uri, _ in results], started


def ensure_kiri_shm_pool(
    num_daemons: int = 4,
    *,
    data_dir: str | os.PathLike[str] = "/dev/shm/kiri",
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    budget: KiriDaemonBudget | None = None,
    persist: bool = False,
) -> list[str]:
    """Start or reuse ``num_daemons`` local Kiri daemons backed by ``/dev/shm`` tmpfs."""
    return _ensure_shm_pool(
        num_daemons,
        data_dir=data_dir,
        kiri_bin=kiri_bin,
        auto_install=auto_install,
        wait_seconds=wait_seconds,
        budget=budget,
        persist=persist,
    )[0]


def _gather_pod_ips(my_ip: str) -> list[str]:
    try:
        import jax

        n_procs = jax.process_count()
    except Exception:
        n_procs = 1
    if n_procs <= 1:
        return [my_ip]
    import numpy as np
    from jax.experimental import multihost_utils

    local_arr = np.frombuffer(my_ip.encode("utf-8")[:64].ljust(64, b"\x00"), dtype=np.uint8)[None, :]
    gathered = np.asarray(multihost_utils.process_allgather(local_arr, tiled=True))
    all_ips = list(
        dict.fromkeys(
            decoded
            for row in gathered
            if (decoded := bytes(row.tolist()).rstrip(b"\x00").decode("utf-8", errors="ignore"))
        )
    )
    return all_ips or [my_ip]


def _ensure_pod_shm_pool(
    num_daemons_per_host: int = 8,
    *,
    data_dir: str | os.PathLike[str] = "/dev/shm/kiri",
    base_port: int = 2375,
    host_ips: list[str] | tuple[str, ...] | None = None,
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    budget: KiriDaemonBudget | None = None,
    expose_bridge: bool = False,
    bridge_token: str | None = None,
    allowed_peers: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[str], list[tuple[str, int]]]:
    if not expose_bridge and host_ips:
        raise ValueError(
            "host_ips requires expose_bridge=True and a bridge_token: remote hosts can only reach this host's "
            "daemons through the authenticated bridge."
        )
    if expose_bridge and not bridge_token:
        raise ValueError("expose_bridge=True requires a shared bridge_token (identical on every host).")
    local_uris, started = _ensure_shm_pool(
        num_daemons_per_host,
        data_dir=data_dir,
        kiri_bin=kiri_bin,
        auto_install=auto_install,
        wait_seconds=wait_seconds,
        budget=budget,
    )
    if not expose_bridge:
        return local_uris, started, []

    opened_bridges: list[tuple[str, int]] = []
    try:
        my_ip = _detect_private_ip()
        norm_my_ip = _normalize_ip_str(my_ip)
        all_ips = list(host_ips) if host_ips else _gather_pod_ips(my_ip)
        peers = list(allowed_peers) if allowed_peers is not None else list(all_ips)
        if my_ip not in peers:
            peers.append(my_ip)
        for idx, uri in enumerate(local_uris):
            port = base_port + idx
            bridge_key = (norm_my_ip, port)
            with _REGISTRY_LOCK:
                existed = bridge_key in _TCP_BRIDGES and _TCP_BRIDGES[bridge_key].is_alive()
                _start_unix_tcp_bridge(uri.removeprefix("unix://"), my_ip, port, token=bridge_token, allowed_peers=peers)
            if not existed:
                opened_bridges.append(bridge_key)
    except BaseException:
        if opened_bridges:
            _close_tcp_bridges(opened_bridges)
        if started:
            shutdown_kiri_daemons(started)
        raise
    return (
        [_format_endpoint(ip, base_port + idx) for ip in all_ips for idx in range(len(local_uris))],
        started,
        opened_bridges,
    )


def ensure_kiri_pod_shm_pool(
    num_daemons_per_host: int = 8,
    *,
    data_dir: str | os.PathLike[str] = "/dev/shm/kiri",
    base_port: int = 2375,
    host_ips: list[str] | tuple[str, ...] | None = None,
    kiri_bin: str | None = None,
    auto_install: bool = False,
    wait_seconds: float = 15.0,
    budget: KiriDaemonBudget | None = None,
    expose_bridge: bool = False,
    bridge_token: str | None = None,
    allowed_peers: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Start RAM-backed Kiri daemons on this host and optionally bridge them pod-wide."""
    return _ensure_pod_shm_pool(
        num_daemons_per_host,
        data_dir=data_dir,
        base_port=base_port,
        host_ips=host_ips,
        kiri_bin=kiri_bin,
        auto_install=auto_install,
        wait_seconds=wait_seconds,
        budget=budget,
        expose_bridge=expose_bridge,
        bridge_token=bridge_token,
        allowed_peers=allowed_peers,
    )[0]


def add_kiri_repo_argument(parser: argparse.ArgumentParser) -> None:
    """Add the release repository option shared by the Kiri setup commands."""
    parser.add_argument(
        "--repo",
        type=validate_kiri_repo,
        default=KIRI_GITHUB_REPO,
        metavar="OWNER/NAME",
        help=f"GitHub release repository (default: {KIRI_GITHUB_REPO}).",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``easydel-install-kiri``."""
    parser = argparse.ArgumentParser(description=f"Install the Kiri container runtime ({KIRI_GITHUB_REPO}).")
    parser.add_argument(
        "--version",
        type=validate_kiri_version,
        default=DEFAULT_KIRI_VERSION,
        help=(
            f"GitHub release tag (default: {DEFAULT_KIRI_VERSION}). Only {sorted(PINNED_KIRI_SHA256)} are pinned; "
            "any other tag also needs --sha256."
        ),
    )
    add_kiri_repo_argument(parser)
    parser.add_argument("--sha256", default=None, help="Expected SHA256 of the release asset (unpinned tags).")
    parser.add_argument("--install-dir", default=None, help="Target directory (default: ~/.local/bin).")
    parser.add_argument("--force", action="store_true", help="Reinstall even if kiri is already present.")
    parser.add_argument("--start", action="store_true", help="Start a persistent `kiri daemon` after install.")
    args = parser.parse_args(argv)
    path = install_kiri(
        version=args.version,
        repo=args.repo,
        install_dir=args.install_dir,
        force=args.force,
        start_daemon=args.start,
        expected_sha256=args.sha256,
    )
    print(f"Installed Kiri at: {path}")
    return 0


__all__ = (
    "DEFAULT_KIRI_VERSION",
    "KIRI_GITHUB_REPO",
    "PINNED_KIRI_SHA256",
    "ensure_kiri_daemon",
    "ensure_kiri_pod_shm_pool",
    "ensure_kiri_shm_pool",
    "install_kiri",
    "kiri_daemon_budget",
    "main",
    "owned_kiri_daemons",
    "resolve_kiri_asset_url",
    "shutdown_kiri_daemons",
    "validate_kiri_download_url",
    "validate_kiri_repo",
    "validate_kiri_version",
)
