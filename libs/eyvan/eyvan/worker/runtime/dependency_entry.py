# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Install per-job declared packages and optional setup steps, then exec the workload."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import site
import subprocess
import sys
import typing as tp
from pathlib import Path

DEFAULT_CACHE_ROOT = Path("/var/lib/eyvan/runtime-envs")
DEFAULT_SHARED_CACHE_ROOT = DEFAULT_CACHE_ROOT.parent
FALLBACK_CACHE_DIR = ".eyvan-runtime-envs"
COMPLETE_MARKER = ".eyvan-complete"
MAX_FETCHED_SETUP_BYTES = 1024 * 1024
_SETUP_FETCH_TIMEOUT_S, _UV_PROBE_TIMEOUT_S = 60.0, 15.0
SETUP_PYTHON_ENV = "EYVAN_PYTHON"
PARENT_PATH_FILE = "_eyvan_parent_environment.pth"


def environment_key(requirements: tp.Sequence[str], setup_identity: str | None = None) -> str:
    """Return a versioned content-addressed key for ``requirements`` and the host interpreter."""
    identity: dict[str, tp.Any] = {
        "format": 3,
        "interpreter": os.path.realpath(sys.executable),
        "version": list(sys.version_info),
        "parent_sites": _parent_site_packages(),
        "requirements": sorted({i.strip() for i in requirements if i.strip()}),
        **({"setup": setup_identity} if setup_identity is not None else {}),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


class SetupStep(tp.NamedTuple):
    script: str
    args: tuple[str, ...]

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps({"script": self.script, "args": list(self.args)}, sort_keys=True).encode()
        ).hexdigest()


def _fetch_setup_script(url: str) -> str:
    import urllib.request

    if not url.startswith("https://"):
        raise RuntimeError(f"setup URL {url!r} must be https://")
    try:
        with urllib.request.urlopen(url, timeout=_SETUP_FETCH_TIMEOUT_S) as r:
            if not str(r.geturl()).startswith("https://"):
                raise RuntimeError(f"setup URL {url!r} redirected away from https")
            body = r.read(MAX_FETCHED_SETUP_BYTES + 1)
    except OSError as error:
        raise RuntimeError(f"could not fetch setup script {url}: {error}") from error
    if len(body) > MAX_FETCHED_SETUP_BYTES:
        raise RuntimeError(f"setup script {url} is larger than {MAX_FETCHED_SETUP_BYTES} bytes")
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RuntimeError(f"setup script {url} is not UTF-8 text") from error


def resolve_setup(document: tp.Mapping[str, tp.Any]) -> SetupStep:
    """Resolve an inline or HTTPS setup step document, verifying optional ``sha256``."""
    args = tuple(str(i) for i in document.get("args") or ())
    script, url = document.get("script"), document.get("url")
    if (script is None) == (url is None):
        raise RuntimeError("a setup step needs exactly one of an inline script or a URL")
    if url is not None:
        script = _fetch_setup_script(str(url))
        if (pinned := document.get("sha256")) is not None and hashlib.sha256(script.encode()).hexdigest() != pinned:
            raise RuntimeError(f"setup script {url} does not match its pinned sha256")
    return SetupStep(str(script), args)


def _run_setup(environment: Path, setup: SetupStep, *, env_root: Path | None = None) -> None:
    script_path = environment / ".eyvan-setup.sh"
    script_path.write_text(setup.script, encoding="utf-8")
    child_env = activate(environment)
    child_env[SETUP_PYTHON_ENV] = str(environment / "bin" / "python")
    resolved_root = env_root if env_root is not None else environment.parent
    child_env.setdefault("EYVAN_RUNTIME_ENV_DIR", str(resolved_root))
    if (uv_cache := uv_cache_dir(resolved_root)) is not None:
        child_env.setdefault("UV_CACHE_DIR", str(uv_cache))
    child_env.pop("EYVAN_JAX_MULTIHOST", None)
    print(f"eyvan: setup step started ({setup.identity[:12]})", file=sys.stderr, flush=True)
    completed = subprocess.run(
        [shutil.which("bash") or "/bin/sh", str(script_path), *setup.args],
        env=child_env,
        cwd=str(environment),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"the setup step exited with status {completed.returncode}")
    print(f"eyvan: setup step complete ({setup.identity[:12]})", file=sys.stderr, flush=True)


def _user_cache_root() -> Path | None:
    return Path(home).expanduser() / ".eyvan" / "runtime-envs" if (home := os.environ.get("HOME")) else None


def _probe_writable_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".writable"
    probe.touch()
    probe.unlink()


def shared_cache_root(env_root: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if env_root is not None:
        if env_root.name == "runtime-envs":
            candidates.append(env_root.parent)
        candidates.append(env_root / ".shared-cache")
    candidates.append(DEFAULT_SHARED_CACHE_ROOT)
    if (user_root := _user_cache_root()) is not None:
        candidates.append(user_root.parent)
    for cand in candidates:
        try:
            _probe_writable_directory(cand)
            return cand
        except OSError:
            continue
    return None


def uv_cache_dir(env_root: Path | None = None) -> Path | None:
    if configured := os.environ.get("UV_CACHE_DIR"):
        return Path(configured)
    if (shared := shared_cache_root(env_root)) is None:
        return None
    target = shared / "uv-cache"
    try:
        _probe_writable_directory(target)
        return target
    except OSError:
        return None


def cache_root() -> Path:
    if configured := os.environ.get("EYVAN_RUNTIME_ENV_DIR"):
        return Path(configured)
    try:
        _probe_writable_directory(DEFAULT_CACHE_ROOT)
        return DEFAULT_CACHE_ROOT
    except OSError as error:
        if (user_root := _user_cache_root()) is not None:
            try:
                _probe_writable_directory(user_root)
                print(
                    f"eyvan: {DEFAULT_CACHE_ROOT} is not writable ({error}); "
                    f"caching this job's packages in {user_root} instead",
                    file=sys.stderr,
                )
                return user_root
            except OSError:
                pass
        print(
            f"eyvan: {DEFAULT_CACHE_ROOT} is not writable ({error}); "
            f"caching this job's packages in ./{FALLBACK_CACHE_DIR} instead, "
            "so only a later run from this same directory reuses them",
            file=sys.stderr,
        )
        return Path.cwd() / FALLBACK_CACHE_DIR


def _working_uv() -> str | None:
    if not (uv := shutil.which("uv")):
        return None
    try:
        r = subprocess.run([uv, "--version"], capture_output=True, text=True, check=False, timeout=_UV_PROBE_TIMEOUT_S)
        return uv if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _install_commands(environment: Path, requirements: tp.Sequence[str]) -> list[list[str]]:
    py = str(environment / "bin" / "python")
    if uv := _working_uv():
        return [
            [uv, "venv", "--python", sys.executable, "--system-site-packages", str(environment)],
            *([[uv, "pip", "install", "--python", py, *requirements]] if requirements else []),
        ]
    return [
        [sys.executable, "-m", "venv", "--system-site-packages", str(environment)],
        *([[py, "-m", "pip", "install", *requirements]] if requirements else []),
    ]


def _parent_site_packages() -> list[str]:
    user_site = site.getusersitepackages() if site.ENABLE_USER_SITE and site.getusersitepackages() in sys.path else ""
    return [p for p in dict.fromkeys((*site.getsitepackages(), user_site)) if p and Path(p).is_dir()]


def _inherit_running_environment(environment: Path) -> None:
    parents = [p for p in _parent_site_packages() if not Path(p).resolve().is_relative_to(environment.resolve())]
    if not parents:
        return
    purelib = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    purelib.mkdir(parents=True, exist_ok=True)
    (purelib / PARENT_PATH_FILE).write_text(
        "".join(f"import site; site.addsitedir({p!r})\n" for p in parents), encoding="utf-8"
    )


def prepare(requirements: tp.Sequence[str], *, root: Path | None = None, setup: SetupStep | None = None) -> Path:
    """Return a cached virtual environment holding ``requirements`` and ``setup``."""
    base = root if root is not None else cache_root()
    base.mkdir(parents=True, exist_ok=True)
    environment = base / environment_key(requirements, setup.identity if setup is not None else None)
    marker = environment / COMPLETE_MARKER
    if marker.exists():
        return environment
    with (base / f"{environment.name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            return environment
        if environment.exists():
            shutil.rmtree(environment, ignore_errors=True)
        install_env = dict(os.environ)
        if (uv_cache := uv_cache_dir(base)) is not None:
            install_env.setdefault("UV_CACHE_DIR", str(uv_cache))
        for index, cmd in enumerate(_install_commands(environment, requirements)):
            completed = subprocess.run(cmd, env=install_env, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                shutil.rmtree(environment, ignore_errors=True)
                detail = (completed.stderr or completed.stdout or "").strip()
                raise RuntimeError(f"installing {', '.join(requirements)} failed:\n{detail}")
            if index == 0:
                _inherit_running_environment(environment)
        if setup is not None:
            try:
                _run_setup(environment, setup, env_root=base)
            except BaseException:
                shutil.rmtree(environment, ignore_errors=True)
                raise
        marker.write_text("\n".join(requirements), encoding="utf-8")
    return environment


def activate(environment: Path, base: tp.Mapping[str, str] | None = None) -> dict[str, str]:
    """Return environment variables prepending ``environment/bin`` to ``PATH``."""
    source = dict(os.environ if base is None else base)
    source["VIRTUAL_ENV"] = str(environment)
    source["PATH"] = f"{environment / 'bin'}{os.pathsep}{source.get('PATH', '')}".rstrip(os.pathsep)
    return source


def main(argv: tp.Sequence[str] | None = None) -> int:
    """Install declared packages and setup step, then exec the workload command."""
    parser = argparse.ArgumentParser(prog="eyvan-dependency-entry")
    parser.add_argument("--require", action="append", default=[], metavar="REQUIREMENT")
    parser.add_argument("--setup", default=None, metavar="JSON")
    parser.add_argument("--setup-file", default=None, metavar="PATH")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(list(argv) if argv is not None else None)
    command = list(arguments.command)
    if command and command[0] == "--":
        del command[0]
    if not command:
        parser.error("a command to execute is required")
    if arguments.setup is not None and arguments.setup_file is not None:
        parser.error("pass at most one of --setup and --setup-file")
    if not arguments.require and arguments.setup is None and arguments.setup_file is None:
        parser.error("at least one --require or a --setup is needed; without one this wrapper does nothing")
    try:
        setup: SetupStep | None = None
        raw_setup, setup_source = arguments.setup, "--setup"
        if raw_setup is None and arguments.setup_file is not None:
            setup_source = "--setup-file"
            try:
                raw_setup = Path(arguments.setup_file).read_text(encoding="utf-8")
            except OSError as error:
                raise RuntimeError(f"could not read --setup-file {arguments.setup_file!r}: {error}") from error
        if raw_setup is not None:
            try:
                document = json.loads(raw_setup)
            except ValueError as error:
                raise RuntimeError(f"{setup_source} is not valid JSON: {error}") from error
            if not isinstance(document, dict):
                raise RuntimeError(f"{setup_source} must be a JSON object")
            setup = resolve_setup(document)
        environment = prepare(arguments.require, setup=setup)
    except RuntimeError as error:
        print(f"eyvan: {error}", file=sys.stderr)
        return 1
    os.environ.update(activate(environment))
    os.execvp(command[0], command)
    raise AssertionError("execvp returned")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
