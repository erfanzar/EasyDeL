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

"""Top-level ``easydel`` CLI (``easydel setup cpu-vm``, ``easydel setup kiri``, ``easydel elarge``)."""

from __future__ import annotations

import argparse
import base64
import contextlib
import ipaddress
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from easydel.environments.kiri_installer import (
    DEFAULT_KIRI_VERSION,
    add_kiri_repo_argument,
    install_kiri,
    resolve_kiri_asset_url,
    validate_kiri_download_url,
    validate_kiri_repo,
    validate_kiri_version,
)
from easydel.environments.runtime import EngineSocketClient

_UNSAFE_REMOTE_PATH_CHARS = frozenset('"`\\$:\n\r\x00')
_REMOTE_CURL_MAX_BYTES = 256 * 1024 * 1024

_REMOTE_KIRI_PREAMBLE = """\
set -euo pipefail
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) URL={url_amd64}; SHA={sha_amd64} ;;
  aarch64|arm64) URL={url_arm64}; SHA={sha_arm64} ;;
  *) echo "Unsupported arch: $ARCH" >&2; exit 1 ;;
esac
mkdir -p "$HOME/.local/bin"
TMP_DEB="" TMP_DIR="" TMP_BIN=""
cleanup() {{ [ -n "${{TMP_DEB:-}}" ] && rm -rf "$TMP_DEB"; [ -n "${{TMP_DIR:-}}" ] && rm -rf "$TMP_DIR"; [ -n "${{TMP_BIN:-}}" ] && rm -rf "$TMP_BIN"; return 0; }}
trap cleanup EXIT
if [ ! -x "$HOME/.local/bin/kiri" ]; then
  TMP_DEB="$(mktemp /tmp/kiri-lite.XXXXXX.deb)"
  curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --max-filesize {max_bytes} "$URL" -o "$TMP_DEB"
  echo "$SHA  $TMP_DEB" | sha256sum -c -
  TMP_DIR="$(mktemp -d /tmp/kiri-extract.XXXXXX)"
  TMP_BIN="$(mktemp "$HOME/.local/bin/.kiri.XXXXXX")"
  (cd "$TMP_DIR" && ar x "$TMP_DEB" && tar -xf data.tar* --wildcards "*/kiri" -O > "$TMP_BIN")
  chmod +x "$TMP_BIN" && mv -f "$TMP_BIN" "$HOME/.local/bin/kiri"
  TMP_BIN=""; rm -rf "$TMP_DEB" "$TMP_DIR"; TMP_DEB=""; TMP_DIR=""
fi
KIRI_BIN="$HOME/.local/bin/kiri"
_kiri_sock_alive() {{ [ -S "$1" ] && curl -fsS --max-time 2 --unix-socket "$1" http://localhost/_ping >/dev/null 2>&1; }}"""

_REMOTE_KIRI_DAEMON = """\
mkdir -p "{daemon_home}/.kiri/run" "{kiri_data}"
if ! _kiri_sock_alive "{sock_path}"; then
  rm -f "{sock_path}"
  HOME="{daemon_home}" KIRI_DATA_DIR="{kiri_data}" setsid nohup "$KIRI_BIN" daemon > "{log_path}" 2>&1 < /dev/null &
  for _i in $(seq 1 100); do if _kiri_sock_alive "{sock_path}"; then break; fi; sleep 0.1; done
  if ! _kiri_sock_alive "{sock_path}"; then echo "Kiri daemon failed to answer /_ping on {sock_path}" >&2; exit 1; fi
fi"""


def _has_control_or_ws(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in text)


def _validate_ssh_target(target: str) -> str:
    """Validate an SSH target (``host`` or ``user@host``), blocking option injection."""
    if not isinstance(target, str):
        raise ValueError(f"Invalid SSH target {target!r}: expected a string.")
    raw = target.strip()
    if not raw or raw.startswith("-") or _has_control_or_ws(raw):
        raise ValueError(f"Invalid SSH target {target!r}: empty, starts with '-', or contains whitespace/control chars.")
    if "@" in raw:
        user, host = raw.split("@", 1)
        if not user or not host or user.startswith("-") or host.startswith("-") or "@" in host:
            raise ValueError(f"Invalid SSH target {target!r}: malformed user@host.")
    return raw


def _validate_ssh_user(user: str | None) -> str | None:
    if user is None:
        return None
    if not (raw := user.strip()) or raw.startswith("-") or "@" in raw or _has_control_or_ws(raw):
        raise ValueError(f"Invalid --user {user!r}.")
    return raw


def _normalize_remote_data_dir(data_dir: str | None) -> str | None:
    """Normalize remote ``--data-dir`` (expanding ``~`` to ``$HOME`` and rejecting unsafe chars/colons)."""
    if data_dir is None:
        return None
    raw = data_dir.strip()
    if raw == "~" or raw.startswith("~/"):
        raw = "$HOME" + raw[1:]
    elif raw.startswith("~"):
        raise ValueError(f"--data-dir {data_dir!r}: '~user' paths are not supported; use an absolute path.")
    rest = raw[5:] if raw == "$HOME" or raw.startswith("$HOME/") else raw
    if any(ch in _UNSAFE_REMOTE_PATH_CHARS for ch in rest):
        raise ValueError(f"--data-dir {data_dir!r} contains unsafe characters or ':'.")
    if rest is raw and not raw.startswith("/"):
        raise ValueError(f"--data-dir {data_dir!r} must be absolute, '~/...' or '$HOME/...'.")
    return raw.rstrip("/") or "/"


def _format_http_endpoint(host: str, port: int) -> str:
    with contextlib.suppress(ValueError):
        if ipaddress.ip_address(host).version == 6:
            return f"http://[{host}]:{port}"
    return f"http://{host}:{port}"


def _build_remote_kiri_script(
    *,
    deb_url_amd64: str,
    deb_sha_amd64: str,
    deb_url_arm64: str,
    deb_sha_arm64: str,
    num_daemons: int,
    data_dir: str | None,
) -> str:
    """Build a self-contained bash script that installs Kiri and boots ``num_daemons`` Unix-socket daemons."""
    if num_daemons <= 0:
        raise ValueError("--num-daemons must be positive.")
    validate_kiri_download_url(deb_url_amd64)
    validate_kiri_download_url(deb_url_arm64)
    data_dir = _normalize_remote_data_dir(data_dir)
    data_root = data_dir or "$HOME/.kiri-vms"
    pre = _REMOTE_KIRI_PREAMBLE.format(
        url_amd64=shlex.quote(deb_url_amd64),
        sha_amd64=shlex.quote(deb_sha_amd64),
        url_arm64=shlex.quote(deb_url_arm64),
        sha_arm64=shlex.quote(deb_sha_arm64),
        max_bytes=_REMOTE_CURL_MAX_BYTES,
    )
    daemons = [
        _REMOTE_KIRI_DAEMON.format(
            daemon_home=(h := "$HOME" if (num_daemons == 1 and data_dir is None) else f"{data_root}/vm-{i}"),
            kiri_data=f"{h}/.kiri",
            sock_path=f"{h}/.kiri/run/docker.sock",
            log_path=f"/tmp/kiri-daemon-{i}.log",
        )
        for i in range(num_daemons)
    ]
    return "\n".join([pre, *daemons, 'echo "KIRI_CPU_VM_READY"']) + "\n"


def _resolve_ssh_key(ssh_key: str | None) -> str | None:
    if ssh_key:
        return ssh_key
    gce = os.path.expanduser("~/.ssh/google_compute_engine")
    return gce if os.path.exists(gce) else None


def _ssh_base_cmd(*, target: str, ssh_key: str | None, extra_opts: tuple[str, ...] = ()) -> list[str]:
    safe_target, key = _validate_ssh_target(target), _resolve_ssh_key(ssh_key)
    opts = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", *extra_opts]
    return ["ssh", *opts, *(["-i", key] if key else []), "--", safe_target]


def _resolve_remote_sock_path(
    *, ssh_target: str, ssh_key: str | None, num_daemons: int, data_dir: str | None, idx: int
) -> str:
    """Resolve the absolute remote Unix socket path (expanding ``$HOME`` on the remote host)."""
    data_dir = _normalize_remote_data_dir(data_dir)
    if data_dir and not data_dir.startswith("$HOME"):
        return f"{data_dir}/vm-{idx}/.kiri/run/docker.sock"
    cmd = [*_ssh_base_cmd(target=ssh_target, ssh_key=ssh_key), 'printf %s "$HOME"']
    remote_home = subprocess.check_output(cmd, text=True).strip()
    if not remote_home.startswith("/") or ":" in remote_home:
        raise RuntimeError(f"Unexpected remote $HOME from {ssh_target}: {remote_home!r}")
    if num_daemons == 1 and not data_dir:
        return f"{remote_home}/.kiri/run/docker.sock"
    root = remote_home + data_dir[5:] if data_dir else f"{remote_home}/.kiri-vms"
    return f"{root}/vm-{idx}/.kiri/run/docker.sock"


def _close_ssh_tunnels(opened_tunnels: list[tuple[str, str]], ctl_dir: str | None) -> None:
    for ctl_path, target in opened_tunnels:
        with contextlib.suppress(Exception):
            subprocess.run(["ssh", "-S", ctl_path, "-O", "exit", "--", target], check=False)
    if ctl_dir is not None:
        shutil.rmtree(ctl_dir, ignore_errors=True)


def _resolve_deb_assets(repo: str, ver: str, args: argparse.Namespace) -> tuple[str, str, str, str]:
    if args.dry_run:
        from easydel.environments.kiri_installer import PINNED_KIRI_SHA256

        ver_num, pinned = ver.lstrip("v"), PINNED_KIRI_SHA256.get(ver, {})
        base = f"https://github.com/{repo}/releases/download/{ver}"
        out = []
        for arch, expected in (("amd64", args.sha256_amd64), ("arm64", args.sha256_arm64)):
            deb = f"kiri-lite_{ver_num}_{arch}.deb"
            out.extend((f"{base}/{deb}", pinned.get(deb, expected or "<sha256-unavailable>")))
        return out[0], out[1], out[2], out[3]
    out = []
    for machine, expected in (("x86_64", args.sha256_amd64), ("arm64", args.sha256_arm64)):
        _, _, url, sha = resolve_kiri_asset_url(
            repo=repo, version=ver, machine=machine, system="linux", expected_sha256=expected
        )
        out.extend((url, sha))
    return out[0], out[1], out[2], out[3]


def cmd_setup_cpu_vm(args: argparse.Namespace) -> int:
    """Provision remote CPU VM(s) with Kiri over SSH and open local port-forwarded tunnels."""
    if args.num_daemons <= 0:
        raise ValueError("--num-daemons must be positive.")
    repo, ver = validate_kiri_repo(args.repo), validate_kiri_version(args.kiri_version)
    args.data_dir = _normalize_remote_data_dir(args.data_dir)
    safe_user = _validate_ssh_user(args.user)
    targets = [_validate_ssh_target(h if "@" in h or not safe_user else f"{safe_user}@{h}") for h in args.hosts]
    deb_amd64, sha_amd64, deb_arm64, sha_arm64 = _resolve_deb_assets(repo, ver, args)
    script = _build_remote_kiri_script(
        deb_url_amd64=deb_amd64,
        deb_sha_amd64=sha_amd64,
        deb_url_arm64=deb_arm64,
        deb_sha_arm64=sha_arm64,
        num_daemons=args.num_daemons,
        data_dir=args.data_dir,
    )
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = f"echo {shlex.quote(encoded)} | base64 -d | bash"

    endpoints, opened_tunnels = [], []
    ctl_dir = None if args.dry_run else tempfile.mkdtemp(prefix="ed-ssh-", dir="/tmp")
    try:
        for host_idx, ssh_target in enumerate(targets):
            if args.dry_run:
                print(f"[dry-run] {ssh_target}:\n{script}")
                base_p = args.port + host_idx * args.num_daemons
                endpoints.extend(_format_http_endpoint("127.0.0.1", base_p + i) for i in range(args.num_daemons))
                continue

            print(f"Provisioning Kiri on {ssh_target}...", flush=True)
            subprocess.run([*_ssh_base_cmd(target=ssh_target, ssh_key=args.ssh_key), remote_cmd], check=True)
            assert ctl_dir is not None
            for idx in range(args.num_daemons):
                local_port = args.port + host_idx * args.num_daemons + idx
                sock_path = _resolve_remote_sock_path(
                    ssh_target=ssh_target,
                    ssh_key=args.ssh_key,
                    num_daemons=args.num_daemons,
                    data_dir=args.data_dir,
                    idx=idx,
                )
                ctl_path = os.path.join(ctl_dir, f"t-{host_idx}-{idx}.sock")
                t_opts = (
                    "-fN",
                    "-M",
                    "-S",
                    ctl_path,
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-L",
                    f"127.0.0.1:{local_port}:{sock_path}",
                )
                subprocess.run(_ssh_base_cmd(target=ssh_target, ssh_key=args.ssh_key, extra_opts=t_opts), check=True)
                opened_tunnels.append((ctl_path, ssh_target))
                endpoint = _format_http_endpoint("127.0.0.1", local_port)
                client = EngineSocketClient(endpoint)
                if not any(client.ping() or (time.sleep(0.2) and False) for _ in range(30)):
                    raise RuntimeError(
                        f"Kiri endpoint {endpoint} did not answer /_ping after provisioning {ssh_target}."
                    )
                endpoints.append(endpoint)
    except BaseException:
        _close_ssh_tunnels(opened_tunnels, ctl_dir)
        raise

    if ctl_dir is not None:
        with contextlib.suppress(OSError):
            os.rmdir(ctl_dir)
    print(f"\nKiri CPU VM pool ready!\nendpoints = {endpoints!r}")
    return 0


def cmd_setup_kiri(args: argparse.Namespace) -> int:
    """Install and optionally start one or more Kiri daemons locally."""
    from easydel.environments.kiri_installer import ensure_kiri_shm_pool

    if args.num_daemons <= 0:
        raise ValueError("--num-daemons must be positive.")
    start_one = bool(args.start and args.data_dir is None and args.num_daemons == 1)
    path = install_kiri(
        version=validate_kiri_version(args.version),
        repo=args.repo,
        install_dir=args.install_dir,
        force=args.force,
        start_daemon=start_one,
        expected_sha256=args.sha256,
    )
    print(f"Kiri ready at: {path}")
    if args.start and (args.data_dir is not None or args.num_daemons > 1):
        data_dir = args.data_dir or "/dev/shm/kiri"
        endpoints = ensure_kiri_shm_pool(
            num_daemons=args.num_daemons, data_dir=data_dir, kiri_bin=path, auto_install=False, persist=True
        )
        print(f"endpoints = {endpoints!r}")
    return 0


def _add_opts(parser: argparse.ArgumentParser, specs: tuple[tuple, ...]) -> None:
    for flag, help_text, *rest in specs:
        kw: dict = {"help": help_text}
        if rest:
            val = rest[0]
            if val is True:
                kw["action"] = "store_true"
            elif isinstance(val, dict):
                kw.update(val)
            else:
                kw.update(default=val, **({"type": int} if isinstance(val, int) else {}))
        parser.add_argument(flag, **kw)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``easydel`` CLI argument parser."""
    parser = argparse.ArgumentParser(prog="easydel", description="EasyDeL CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    setup_sub = sub.add_parser("setup", help="Provision local or remote runtimes.").add_subparsers(
        dest="setup_target", required=True
    )

    cpu_vm = setup_sub.add_parser("cpu-vm", help="Install & start Kiri on remote CPU VM(s) over SSH tunnels.")
    add_kiri_repo_argument(cpu_vm)
    _add_opts(
        cpu_vm,
        (
            ("hosts", "Target CPU VM IP(s) or user@host.", {"nargs": "+"}),
            ("--user", "SSH username if not included in host."),
            ("--ssh-key", "Path to SSH private key."),
            ("--port", "Base local port for SSH-forwarded Kiri endpoints.", 2375),
            ("--num-daemons", "Independent Kiri daemons per CPU VM.", 1),
            ("--data-dir", "Base KIRI_DATA_DIR on remote CPU VM."),
            ("--kiri-version", f"Kiri release tag (default: {DEFAULT_KIRI_VERSION}).", DEFAULT_KIRI_VERSION),
            ("--sha256-amd64", "Expected SHA256 of amd64 .deb (unpinned tags)."),
            ("--sha256-arm64", "Expected SHA256 of arm64 .deb (unpinned tags)."),
            ("--dry-run", "Print provisioning script without running SSH.", True),
        ),
    )
    cpu_vm.set_defaults(func=cmd_setup_cpu_vm)

    kiri_local = setup_sub.add_parser("kiri", help="Install (and optionally start) Kiri on this host.")
    add_kiri_repo_argument(kiri_local)
    _add_opts(
        kiri_local,
        (
            ("--version", f"Kiri release tag (default: {DEFAULT_KIRI_VERSION}).", DEFAULT_KIRI_VERSION),
            ("--sha256", "Expected SHA256 of release asset (unpinned tags)."),
            ("--install-dir", "Target directory (default: ~/.local/bin)."),
            ("--data-dir", "Optional RAM-backed data dir (e.g. /dev/shm/kiri)."),
            ("--num-daemons", "Number of local Kiri daemons to start.", 1),
            ("--force", "Reinstall even if already present.", True),
            ("--start", "Start `kiri daemon` after install.", True),
        ),
    )
    kiri_local.set_defaults(func=cmd_setup_kiri)

    elarge_p = sub.add_parser("elarge", help="Run EasyDeL eLarge YAML train/eval/serve runner.")
    elarge_p.add_argument("elarge_args", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``easydel`` CLI."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "elarge":
        from easydel.scripts.elarge import main as elarge_main

        return int(elarge_main(argv_list[1:]) or 0)
    args = build_parser().parse_args(argv_list)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
