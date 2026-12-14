# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared remote job orchestration and stdlib runner scripts for Google Colab runtimes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import tempfile
import typing as tp
from pathlib import Path

from eyvan.capacity.providers.colab.cli import (
    ColabCliRuntime,
    validate_colab_packages,
    validate_colab_remote_path,
)

COLAB_REMOTE_ROOT = "/tmp/eyvan"
_MAX_LOG_BYTES_DEFAULT = 262_144

# Stdlib-only remote callable runner uploaded per job; requires only `cloudpickle`
# in the target interpreter and writes Eyvan's exact EYVAN-CALLABLE-RESULT wire format.
_COLAB_CALLABLE_RUNNER_SOURCE = r"""#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import inspect
import json
import os
import stat
import sys
import tarfile
import traceback
from pathlib import Path

FORMAT_VERSION = 1
RESULT_MAGIC = b"EYVAN-CALLABLE-RESULT\n"


def _py_mm() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _verify_bytes(data: bytes, *, sha256: str, signature: str | None, signing_key: bytes | None, label: str) -> None:
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, sha256):
        raise ValueError(f"{label} digest mismatch")
    if signing_key is not None:
        expected = hmac.new(signing_key, data, hashlib.sha256).hexdigest()
        if not signature or not hmac.compare_digest(expected, signature):
            raise ValueError(f"{label} signature mismatch")


def _safe_extract_tar(archive_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name
            if not name or name.startswith("/") or name.startswith("\\"):
                raise ValueError(f"unsafe absolute workspace path: {name!r}")
            parts = Path(name).parts
            if any(part == ".." for part in parts):
                raise ValueError(f"unsafe traversal workspace path: {name!r}")
            target = (root / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"workspace path escapes destination: {name!r}")
            if member.isdev() or member.isfifo() or member.ischr() or member.isblk():
                raise ValueError(f"unsafe special file in workspace: {name!r}")
            if member.issym():
                link_target = Path(member.linkname)
                if link_target.is_absolute():
                    raise ValueError(f"unsafe absolute symlink in workspace: {name!r}")
                resolved_link = (target.parent / link_target).resolve()
                if resolved_link != root and root not in resolved_link.parents:
                    raise ValueError(f"unsafe symlink escaping workspace: {name!r}")
            if member.islnk():
                link_target = (root / member.linkname).resolve()
                if link_target != root and root not in link_target.parents:
                    raise ValueError(f"unsafe hardlink escaping workspace: {name!r}")
        for member in tf.getmembers():
            if member.isdir():
                (root / member.name).mkdir(parents=True, exist_ok=True)
            elif member.issym():
                out = root / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.exists() or out.is_symlink():
                    out.unlink()
                os.symlink(member.linkname, out)
            elif member.islnk():
                out = root / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.exists() or out.is_symlink():
                    out.unlink()
                os.link(root / member.linkname, out)
            elif member.isreg():
                out = root / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, open(out, "wb") as dst:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            dst.write(chunk)
                    mode = stat.S_IMODE(member.mode) & 0o777
                    if mode:
                        os.chmod(out, mode)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--callable-sha256", required=True)
    parser.add_argument("--callable-python", required=True)
    parser.add_argument("--callable-signature", default=None)
    parser.add_argument("--workspace-tar", default=None)
    parser.add_argument("--workspace-sha256", default=None)
    parser.add_argument("--workspace-signature", default=None)
    args = parser.parse_args()

    job_dir = Path(args.job_dir)
    error_path = job_dir / "error.json"
    result_path = job_dir / "result.bin"
    raw_key = os.environ.get("EYVAN_CALLABLE_SIGNING_KEY")
    signing_key = raw_key.encode("utf-8") if raw_key else None

    try:
        cur_py = _py_mm()
        if cur_py != args.callable_python:
            raise ValueError(f"callable requires Python {args.callable_python}; current runtime is {cur_py}")
        import cloudpickle

        if args.workspace_tar:
            ws_tar = Path(args.workspace_tar)
            ws_bytes = ws_tar.read_bytes()
            if not args.workspace_sha256:
                raise ValueError("workspace sha256 is required when workspace archive is provided")
            _verify_bytes(
                ws_bytes,
                sha256=args.workspace_sha256,
                signature=args.workspace_signature,
                signing_key=signing_key,
                label="workspace archive",
            )
            ws_dir = job_dir / "workspace"
            _safe_extract_tar(ws_tar, ws_dir)
            ws_str = str(ws_dir)
            if ws_str not in sys.path:
                sys.path.insert(0, ws_str)
            os.chdir(ws_dir)

        callable_bytes = (job_dir / "callable.bin").read_bytes()
        _verify_bytes(
            callable_bytes,
            sha256=args.callable_sha256,
            signature=args.callable_signature,
            signing_key=signing_key,
            label="callable artifact",
        )
        fn = cloudpickle.loads(callable_bytes)
        if not callable(fn):
            raise ValueError("callable artifact did not deserialize to a callable")
        value = fn()
        if inspect.isawaitable(value):
            value = asyncio.run(value)

        payload = cloudpickle.dumps(value)
        sig = hmac.new(signing_key, payload, hashlib.sha256).hexdigest() if signing_key else None
        header = {
            "format_version": FORMAT_VERSION,
            "python": _py_mm(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "signature": sig,
        }
        artifact = (
            RESULT_MAGIC
            + json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            + b"\n"
            + payload
        )
        _atomic_write_bytes(result_path, artifact)
        return 0
    except BaseException as exc:
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        sys.stderr.flush()
        _atomic_write_json(
            error_path,
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": tb[-16384:],
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""

# Stdlib-only POSIX supervisor that launches a detached child process group,
# forwards SIGUSR1/SIGTERM safely (never killed by Linux dash SIGUSR1 default),
# captures logs to job.log, and atomically records state.json.
_COLAB_SUPERVISOR_SOURCE = r"""#!/usr/bin/env python3
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def _utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: dict[str, object]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _run_setup(job_dir: Path, setup: dict[str, object], env: dict[str, str], log_fd: int) -> int:
    script_path = job_dir / "setup.sh"
    if isinstance(setup.get("url"), str) and setup["url"]:
        url = str(setup["url"])
        if not url.startswith("https://"):
            os.write(log_fd, b"eyvan setup error: setup URL must use https://\n")
            return 2
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        expected_sha = setup.get("sha256")
        if isinstance(expected_sha, str) and expected_sha:
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected_sha:
                os.write(log_fd, f"eyvan setup error: sha256 mismatch ({actual} != {expected_sha})\n".encode("utf-8"))
                return 2
        script_path.write_bytes(data)
    elif isinstance(setup.get("script"), str):
        script_path.write_text(str(setup["script"]), encoding="utf-8")
    else:
        return 0
    os.chmod(script_path, 0o700)
    raw_args = setup.get("args")
    args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
    shell_bin = shutil.which("bash") or "/bin/sh"
    proc = subprocess.run(
        [shell_bin, str(script_path), *args],
        stdin=subprocess.DEVNULL,
        stdout=log_fd,
        stderr=log_fd,
        env=env,
        cwd=str(job_dir),
        check=False,
    )
    return int(proc.returncode)


def _launch(job_dir: Path) -> int:
    state_path = job_dir / "state.json"
    _atomic_write_json(
        state_path,
        {
            "status": "PENDING",
            "message": "launching Colab workload",
            "started_at": _utcnow(),
            "supervisor_pid": None,
            "child_pid": None,
            "child_pgid": None,
            "exit_code": None,
            "finished_at": None,
        },
    )
    supervisor_proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run", str(job_dir)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    state: dict[str, object] = {"supervisor_pid": supervisor_proc.pid}
    while time.monotonic() < deadline:
        current = _read_json(state_path)
        if current is not None and current.get("status") != "PENDING":
            state = current
            break
        if supervisor_proc.poll() is not None:
            current = _read_json(state_path)
            if current is not None:
                state = current
            break
        time.sleep(0.02)
    sys.stdout.write(json.dumps(state, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


def _run(job_dir: Path) -> int:
    state_path = job_dir / "state.json"
    spec_path = job_dir / "spec.json"
    log_path = job_dir / "job.log"
    stop_flag = job_dir / "stop.flag"
    error_path = job_dir / "error.json"
    started_at = _utcnow()

    child_holder: dict[str, int | None] = {"pgid": None}

    def _forward_signal(signum: int, _frame: object) -> None:
        pgid = child_holder.get("pgid")
        if pgid is not None:
            try:
                os.killpg(pgid, signum)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, _forward_signal)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _forward_signal)

    spec = _read_json(spec_path)
    if spec is None:
        _atomic_write_json(
            state_path,
            {
                "status": "FAILED",
                "message": "missing or corrupt Colab job spec.json",
                "started_at": started_at,
                "finished_at": _utcnow(),
                "supervisor_pid": os.getpid(),
                "child_pid": None,
                "child_pgid": None,
                "exit_code": 2,
            },
        )
        return 2

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    raw_env = spec.get("env")
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            if isinstance(k, str) and isinstance(v, str):
                env[k] = v

    raw_python_bin = spec.get("python_bin")
    if isinstance(raw_python_bin, str) and raw_python_bin.strip():
        py_path = Path(raw_python_bin.strip())
        bin_dir = str(py_path.parent)
        existing_path = env.get("PATH", "")
        if bin_dir and bin_dir not in existing_path.split(os.pathsep):
            env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
        if (py_path.parent.parent / "pyvenv.cfg").is_file():
            env["VIRTUAL_ENV"] = str(py_path.parent.parent)

    cwd = str(spec.get("cwd")) if isinstance(spec.get("cwd"), str) and spec.get("cwd") else str(job_dir)
    os.makedirs(cwd, exist_ok=True)
    log_fd = os.open(log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
        raw_setup = spec.get("setup")
        if isinstance(raw_setup, dict):
            _atomic_write_json(
                state_path,
                {
                    "status": "RUNNING",
                    "message": "running workload setup step",
                    "started_at": started_at,
                    "finished_at": None,
                    "supervisor_pid": os.getpid(),
                    "child_pid": None,
                    "child_pgid": None,
                    "exit_code": None,
                },
            )
            setup_rc = _run_setup(job_dir, raw_setup, env, log_fd)
            if setup_rc != 0:
                _atomic_write_json(
                    state_path,
                    {
                        "status": "FAILED",
                        "message": f"setup step failed with exit code {setup_rc}",
                        "started_at": started_at,
                        "finished_at": _utcnow(),
                        "supervisor_pid": os.getpid(),
                        "child_pid": None,
                        "child_pgid": None,
                        "exit_code": setup_rc,
                    },
                )
                return setup_rc

        raw_argv = spec.get("argv")
        raw_shell = spec.get("shell_command")
        if isinstance(raw_argv, list) and raw_argv:
            cmd = [str(a) for a in raw_argv]
        elif isinstance(raw_shell, str) and raw_shell.strip():
            # Prepend SIGUSR1 trap so Linux dash does not abort the wrapper shell on reclaim notice.
            cmd = ["/bin/sh", "-c", f"trap ':' USR1; {raw_shell}"]
        else:
            raise ValueError("Colab job spec requires either argv or shell_command")

        child = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fd,
            stderr=log_fd,
            close_fds=True,
            start_new_session=True,
            env=env,
            cwd=cwd,
        )
        pgid = os.getpgid(child.pid)
        child_holder["pgid"] = pgid
        _atomic_write_json(
            state_path,
            {
                "status": "RUNNING",
                "message": "Colab workload is running",
                "started_at": started_at,
                "finished_at": None,
                "supervisor_pid": os.getpid(),
                "child_pid": child.pid,
                "child_pgid": pgid,
                "exit_code": None,
            },
        )
        rc = int(child.wait())
        finished_at = _utcnow()
        if rc == 0:
            status = "SUCCEEDED"
            message = "Colab workload succeeded"
        elif stop_flag.exists():
            status = "STOPPED"
            message = f"Colab workload stopped (exit code {rc})"
        else:
            status = "FAILED"
            err = _read_json(error_path)
            if err and isinstance(err.get("type"), str):
                err_msg = str(err.get("message") or "")
                message = f"{err['type']}: {err_msg}" if err_msg else str(err["type"])
            else:
                message = f"Colab workload failed with exit code {rc}"
        _atomic_write_json(
            state_path,
            {
                "status": status,
                "message": message,
                "started_at": started_at,
                "finished_at": finished_at,
                "supervisor_pid": os.getpid(),
                "child_pid": child.pid,
                "child_pgid": pgid,
                "exit_code": rc,
            },
        )
        return 0
    except BaseException as exc:
        _atomic_write_json(
            state_path,
            {
                "status": "FAILED",
                "message": f"Colab supervisor error: {type(exc).__name__}: {exc}",
                "started_at": started_at,
                "finished_at": _utcnow(),
                "supervisor_pid": os.getpid(),
                "child_pid": None,
                "child_pgid": None,
                "exit_code": 1,
            },
        )
        return 1
    finally:
        os.close(log_fd)


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in {"launch", "run"}:
        sys.stderr.write("usage: supervisor.py {launch|run} <job_dir>\n")
        return 2
    job_dir = Path(sys.argv[2])
    return _launch(job_dir) if sys.argv[1] == "launch" else _run(job_dir)


if __name__ == "__main__":
    raise SystemExit(main())
"""


def remote_job_dir(job_id: str, *, root: str = COLAB_REMOTE_ROOT) -> str:
    """Return a deterministic, safe remote directory path for one Colab job."""

    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:24]
    return validate_colab_remote_path(f"{root.rstrip('/')}/jobs/{digest}")


def _extract_last_json_object(text: str) -> dict[str, tp.Any]:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise RuntimeError(f"expected JSON payload from Colab runtime, got: {text.strip()[:300]!r}")


def ensure_colab_python_env(
    runtime: ColabCliRuntime,
    session: str,
    *,
    target_python: str | None = None,
    dependencies: tp.Sequence[str] = (),
    match_python_version: bool = True,
    require_cloudpickle: bool = True,
    timeout_s: float = 600.0,
) -> str:
    """Ensure a compatible Python interpreter and dependencies exist inside ``session``.

    When the Colab runtime's active Python already matches ``target_python`` (or
    ``target_python`` is ``None``), preserves Colab's preinstalled CUDA/TPU
    packages and installs missing packages via ``colab install``. When versions
    differ and ``match_python_version=True``, creates and caches a matching venv
    under ``/tmp/eyvan/venvs/py<X.Y>`` using ``uv`` (or ``python<X.Y> -m venv``).
    """

    validated_deps = validate_colab_packages(dependencies)
    probe_code = (
        "import importlib.util, json, shutil, sys; "
        "print(json.dumps({'exe': sys.executable, "
        "'py': f'{sys.version_info.major}.{sys.version_info.minor}', "
        "'cloudpickle': importlib.util.find_spec('cloudpickle') is not None, "
        "'uv': shutil.which('uv')}))"
    )
    probe = runtime.ssh_run(session, ("python3", "-c", probe_code), timeout_s=min(timeout_s, 60.0))
    info = _extract_last_json_object(probe.stdout)
    remote_exe = str(info.get("exe") or "python3")
    remote_py = str(info.get("py") or "")
    has_cloudpickle = bool(info.get("cloudpickle"))

    if target_python is None or remote_py == target_python:
        to_install = list(validated_deps)
        if require_cloudpickle and not has_cloudpickle:
            to_install.insert(0, "cloudpickle")
        if to_install:
            runtime.install_packages(session, to_install, timeout_s=timeout_s)
        return remote_exe

    if not match_python_version:
        raise RuntimeError(
            f"Colab session {session!r} runs Python {remote_py}, which does not match callable Python "
            f"{target_python}; pass ColabConfig(..., match_python_version=True) to auto-provision a matching venv"
        )

    venv_dir = validate_colab_remote_path(f"{COLAB_REMOTE_ROOT}/venvs/py{target_python}")
    venv_python = validate_colab_remote_path(f"{venv_dir}/bin/python")
    needed = list(validated_deps)
    if require_cloudpickle:
        needed = ["cloudpickle", *needed]
    dep_hash = hashlib.sha256("\n".join(needed).encode("utf-8")).hexdigest()[:16]
    stamp_path = validate_colab_remote_path(f"{venv_dir}/.eyvan-deps-{dep_hash}")

    quoted_venv = shlex.quote(venv_dir)
    quoted_py = shlex.quote(venv_python)
    quoted_ver = shlex.quote(target_python)
    quoted_stamp = shlex.quote(stamp_path)
    pkgs_joined = " ".join(shlex.quote(p) for p in needed)

    lines = [
        "set -eu",
        f"mkdir -p {shlex.quote(f'{COLAB_REMOTE_ROOT}/venvs')}",
        f"if [ ! -x {quoted_py} ]; then",
        "  if command -v uv >/dev/null 2>&1; then",
        f"    uv venv --python {quoted_ver} {quoted_venv}",
        f"  elif command -v python{target_python} >/dev/null 2>&1; then",
        f"    python{target_python} -m venv {quoted_venv}",
        "  else",
        "    python3 -m pip install -q uv",
        f"    uv venv --python {quoted_ver} {quoted_venv}",
        "  fi",
        "fi",
    ]
    if needed:
        lines.extend(
            [
                f"if [ ! -f {quoted_stamp} ]; then",
                "  if command -v uv >/dev/null 2>&1; then",
                f"    uv pip install --python {quoted_py} {pkgs_joined}",
                "  else",
                f"    {quoted_py} -m pip install -q {pkgs_joined}",
                "  fi",
                f"  : > {quoted_stamp}",
                "fi",
            ]
        )
    lines.append(f"printf '%s\\n' {quoted_py}")
    runtime.ssh_run(session, "\n".join(lines), timeout_s=timeout_s)
    return venv_python


def stage_and_launch_job(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    argv: tp.Sequence[str] | None = None,
    shell_command: str | None = None,
    env: tp.Mapping[str, str] | None = None,
    cwd: str | None = None,
    setup: tp.Mapping[str, tp.Any] | None = None,
    python_bin: str | None = None,
    extra_files: tp.Mapping[str, bytes] | None = None,
    timeout_s: float = 120.0,
) -> dict[str, tp.Any]:
    """Upload job artifacts and supervisor into ``job_dir`` and launch detached execution."""

    validated_dir = validate_colab_remote_path(job_dir)
    if (argv is None) == (shell_command is None):
        raise ValueError("stage_and_launch_job requires exactly one of argv or shell_command")

    runtime.ssh_run(
        session,
        f"mkdir -p {shlex.quote(validated_dir)} && chmod 700 {shlex.quote(validated_dir)}",
        timeout_s=min(timeout_s, 60.0),
    )

    spec: dict[str, tp.Any] = {
        "env": dict(env or {}),
        "cwd": cwd or validated_dir,
    }
    if argv is not None:
        spec["argv"] = [str(a) for a in argv]
    if shell_command is not None:
        spec["shell_command"] = shell_command
    if setup is not None:
        spec["setup"] = dict(setup)
    if python_bin is not None and python_bin.strip():
        spec["python_bin"] = python_bin.strip()

    with tempfile.TemporaryDirectory(prefix="eyvan-colab-stage-") as staging_root:
        stage_dir = Path(staging_root)
        uploads: list[tuple[Path, str]] = []

        sup_local = stage_dir / "supervisor.py"
        sup_local.write_text(_COLAB_SUPERVISOR_SOURCE, encoding="utf-8")
        os.chmod(sup_local, 0o700)
        uploads.append((sup_local, validate_colab_remote_path(f"{validated_dir}/supervisor.py")))

        spec_local = stage_dir / "spec.json"
        spec_local.write_text(json.dumps(spec, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        os.chmod(spec_local, 0o600)
        uploads.append((spec_local, validate_colab_remote_path(f"{validated_dir}/spec.json")))

        for filename, content in (extra_files or {}).items():
            if "/" in filename or "\\" in filename or filename in {"", ".", ".."}:
                raise ValueError(f"invalid staged filename {filename!r}")
            local_file = stage_dir / filename
            local_file.write_bytes(content)
            os.chmod(local_file, 0o600)
            uploads.append((local_file, validate_colab_remote_path(f"{validated_dir}/{filename}")))

        for local_file, remote_target in uploads:
            runtime.upload(session, local_file, remote_target, timeout_s=timeout_s)

    remote_sup = validate_colab_remote_path(f"{validated_dir}/supervisor.py")
    launch_res = runtime.ssh_run(
        session,
        ("python3", remote_sup, "launch", validated_dir),
        timeout_s=timeout_s,
    )
    return _extract_last_json_object(launch_res.stdout)


def poll_remote_job(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    timeout_s: float = 30.0,
) -> dict[str, tp.Any]:
    """Inspect a detached Colab job's state.json and liveness in one SSH round-trip."""

    validated_dir = validate_colab_remote_path(job_dir)
    probe_script = "\n".join(
        (
            "import json, os, sys",
            "from pathlib import Path",
            "d = Path(sys.argv[1])",
            "sp = d / 'state.json'",
            "ep = d / 'error.json'",
            "state = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {}",
            "alive = False",
            "for p in (state.get('child_pid'), state.get('supervisor_pid')):",
            "    if isinstance(p, int) and p > 0:",
            "        try:",
            "            os.kill(p, 0)",
            "            alive = True",
            "            break",
            "        except OSError:",
            "            pass",
            "err = json.loads(ep.read_text(encoding='utf-8')) if ep.is_file() else None",
            "print(json.dumps({'exists': sp.is_file(), 'state': state, 'alive': alive, 'error': err}, sort_keys=True))",
        )
    )
    out = runtime.ssh_run(session, ("python3", "-c", probe_script, validated_dir), timeout_s=timeout_s)
    return _extract_last_json_object(out.stdout)


_COLAB_LOG_CURSOR_RE = re.compile(r"^b(0|[1-9][0-9]*)$")


def read_remote_log_page(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    after: str = "",
    limit: int = 200,
    is_terminal: bool = False,
    max_bytes: int = _MAX_LOG_BYTES_DEFAULT,
    timeout_s: float = 30.0,
) -> tuple[tuple[tuple[str, str], ...], str, bool, str]:
    """Read incremental lines from ``<job_dir>/job.log`` starting after byte cursor ``after``.

    Returns ``(records, next_cursor, unavailable, detail)`` where each record is
    ``(line_text, cursor)`` using ``b<byte_offset>`` cursors.
    """

    validated_dir = validate_colab_remote_path(job_dir)
    if not after:
        offset = 0
    elif (match := _COLAB_LOG_CURSOR_RE.fullmatch(after)) is None:
        return (), after, True, f"invalid colab-cli log cursor {after!r}"
    else:
        offset = int(match.group(1))

    max_lines = max(1, int(limit))
    byte_cap = max(1, int(max_bytes))
    page_script = "\n".join(
        (
            "import json, os, sys",
            "from pathlib import Path",
            "p = Path(sys.argv[1]) / 'job.log'",
            "offset = int(sys.argv[2])",
            "max_lines = int(sys.argv[3])",
            "byte_cap = int(sys.argv[4])",
            "is_terminal = sys.argv[5] == '1'",
            "if not p.is_file():",
            "    if offset > 0:",
            "        print(json.dumps({'unavailable': True, 'detail': f'colab log missing after cursor b{offset}'}))",
            "    else:",
            "        print(json.dumps({'unavailable': False, 'records': [], 'next_cursor': ''}))",
            "    sys.exit(0)",
            "with p.open('rb') as f:",
            "    size = os.fstat(f.fileno()).st_size",
            "    if offset > size:",
            "        msg = f'colab log cursor b{offset} exceeds size {size}'",
            "        print(json.dumps({'unavailable': True, 'detail': msg}))",
            "        sys.exit(0)",
            "    if offset == size:",
            "        cur = f'b{offset}' if offset else ''",
            "        print(json.dumps({'unavailable': False, 'records': [], 'next_cursor': cur}))",
            "        sys.exit(0)",
            "    f.seek(offset)",
            "    records = []",
            "    read_total = 0",
            "    while len(records) < max_lines and read_total < byte_cap:",
            "        raw = f.readline(byte_cap - read_total)",
            "        if not raw:",
            "            break",
            "        if not raw.endswith(b'\\n') and offset + len(raw) >= size and not is_terminal:",
            "            break",
            "        offset += len(raw)",
            "        read_total += len(raw)",
            "        msg = raw.rstrip(b'\\r\\n').decode('utf-8', errors='replace')",
            "        records.append([msg, f'b{offset}'])",
            "    nxt = records[-1][1] if records else (f'b{offset}' if offset else '')",
            "    print(json.dumps({'unavailable': False, 'records': records, 'next_cursor': nxt}))",
        )
    )
    out = runtime.ssh_run(
        session,
        (
            "python3",
            "-c",
            page_script,
            validated_dir,
            str(offset),
            str(max_lines),
            str(byte_cap),
            "1" if is_terminal else "0",
        ),
        check=False,
        timeout_s=timeout_s,
    )
    if out.returncode != 0:
        detail = (out.stderr or out.stdout or f"colab log probe exited {out.returncode}").strip()
        return (), after, True, detail[:300]
    try:
        payload = _extract_last_json_object(out.stdout)
    except RuntimeError as exc:
        return (), after, True, str(exc)
    if payload.get("unavailable"):
        return (), after, True, str(payload.get("detail") or "colab log unavailable")
    raw_records = payload.get("records")
    parsed: list[tuple[str, str]] = []
    if isinstance(raw_records, list):
        for item in raw_records:
            if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], str):
                parsed.append((item[0], item[1]))
    next_cursor = str(payload.get("next_cursor") or after)
    return tuple(parsed), next_cursor, False, ""


def read_remote_logs(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    max_bytes: int = _MAX_LOG_BYTES_DEFAULT,
    timeout_s: float = 30.0,
) -> str:
    """Read up to ``max_bytes`` from the tail of ``<job_dir>/job.log``."""

    validated_dir = validate_colab_remote_path(job_dir)
    limit = max(1, int(max_bytes))
    read_script = "\n".join(
        (
            "import os, sys",
            "from pathlib import Path",
            "p = Path(sys.argv[1]) / 'job.log'",
            "limit = int(sys.argv[2])",
            "if p.is_file():",
            "    with p.open('rb') as f:",
            "        f.seek(0, os.SEEK_END)",
            "        size = f.tell()",
            "        f.seek(max(0, size - limit))",
            "        sys.stdout.write(f.read().decode('utf-8', errors='replace'))",
        )
    )
    out = runtime.ssh_run(
        session,
        ("python3", "-c", read_script, validated_dir, str(limit)),
        check=False,
        timeout_s=timeout_s,
    )
    return out.stdout if out.returncode == 0 else ""


def signal_remote_job(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    sig_name: tp.Literal["TERM", "USR1", "KILL"] = "TERM",
    notice: tp.Mapping[str, tp.Any] | None = None,
    timeout_s: float = 30.0,
) -> bool:
    """Deliver a signal to a detached Colab job's process group (and optional reclaim notice)."""

    validated_dir = validate_colab_remote_path(job_dir)
    if sig_name not in {"TERM", "USR1", "KILL"}:
        raise ValueError(f"unsupported Colab job signal {sig_name!r}")
    notice_payload = json.dumps(dict(notice), sort_keys=True) if notice is not None else ""
    sig_script = "\n".join(
        (
            "import json, os, signal, sys",
            "from pathlib import Path",
            "d = Path(sys.argv[1])",
            "sig_name = sys.argv[2]",
            "notice_raw = sys.argv[3]",
            "sp = d / 'state.json'",
            "if notice_raw:",
            "    np = d / 'reclaim.notice.json'",
            "    tmp = d / '.reclaim.notice.tmp'",
            "    tmp.write_text(notice_raw, encoding='utf-8')",
            "    os.replace(tmp, np)",
            "if sig_name in ('TERM', 'KILL'):",
            "    (d / 'stop.flag').write_text('1', encoding='utf-8')",
            "state = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {}",
            "sig = getattr(signal, f'SIG{sig_name}', signal.SIGTERM)",
            "delivered = False",
            "for target, is_group in ((state.get('child_pgid'), True), (state.get('supervisor_pid'), False)):",
            "    if isinstance(target, int) and target > 0:",
            "        try:",
            "            os.killpg(target, sig) if is_group else os.kill(target, sig)",
            "            delivered = True",
            "            break",
            "        except OSError:",
            "            pass",
            "print(json.dumps({'delivered': delivered}))",
        )
    )
    out = runtime.ssh_run(
        session,
        ("python3", "-c", sig_script, validated_dir, sig_name, notice_payload),
        check=False,
        timeout_s=timeout_s,
    )
    if out.returncode != 0:
        return False
    try:
        return bool(_extract_last_json_object(out.stdout).get("delivered"))
    except RuntimeError:
        return False


def read_remote_checkpoint_uri(
    runtime: ColabCliRuntime,
    session: str,
    *,
    job_dir: str,
    timeout_s: float = 20.0,
) -> str | None:
    """Read an optional checkpoint receipt URI written by a Colab workload."""

    validated_dir = validate_colab_remote_path(job_dir)
    read_script = "\n".join(
        (
            "import json, sys",
            "from pathlib import Path",
            "p = Path(sys.argv[1]) / 'checkpoint.receipt.json'",
            "uri = json.loads(p.read_text(encoding='utf-8')).get('checkpoint_uri') if p.is_file() else None",
            "print(json.dumps({'uri': uri}))",
        )
    )
    out = runtime.ssh_run(session, ("python3", "-c", read_script, validated_dir), check=False, timeout_s=timeout_s)
    if out.returncode != 0:
        return None
    try:
        uri = _extract_last_json_object(out.stdout).get("uri")
    except RuntimeError:
        return None
    return uri.strip() if isinstance(uri, str) and uri.strip() else None


def callable_runner_source() -> bytes:
    """Return UTF-8 bytes of Eyvan's standalone Colab callable runner script."""

    return _COLAB_CALLABLE_RUNNER_SOURCE.encode("utf-8")


__all__ = (
    "COLAB_REMOTE_ROOT",
    "callable_runner_source",
    "ensure_colab_python_env",
    "poll_remote_job",
    "read_remote_checkpoint_uri",
    "read_remote_log_page",
    "read_remote_logs",
    "remote_job_dir",
    "signal_remote_job",
    "stage_and_launch_job",
)
