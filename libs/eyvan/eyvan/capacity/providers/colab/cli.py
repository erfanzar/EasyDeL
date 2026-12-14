# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Typed wrapper around ``google-colab-cli`` (``colab``) with isolated session state."""

from __future__ import annotations

import os
import shutil
import subprocess
import typing as tp
from dataclasses import dataclass
from pathlib import Path

from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers.colab.types import (
    COLAB_AUTH_MODES,
    COLAB_GPUS,
    COLAB_TPUS,
    ColabAccelerator,
    ColabAcceleratorKind,
    ColabAuthMode,
    format_colab_endpoint,
    normalize_colab_accelerator,
    parse_colab_endpoint,
    validate_colab_packages,
    validate_colab_remote_path,
    validate_colab_session_name,
)

_CONFIG_SIGNATURES = (
    "not logged in",
    "colab login",
    "oauth",
    "credential",
    "unauthorized",
    "unauthenticated",
    "permission denied",
    "forbidden",
    "unknown flag",
    "no such option",
    "unrecognized arguments",
    "invalid choice",
    "invalid accelerator",
    "not found on path",
)
_QUOTA_SIGNATURES = (
    "compute unit",
    "quota",
    "usage limit",
    "too many sessions",
    "max sessions",
    "session limit",
    "limit exceeded",
    "cannot assign you a",
)
_STOCKOUT_SIGNATURES = (
    "cannot connect to gpu",
    "cannot connect to tpu",
    "no backend available",
    "stockout",
    "resource exhausted",
    "exhausted",
    "no gpu available",
    "no tpu available",
    "insufficient capacity",
)
_PREEMPTED_SIGNATURES = (
    "runtime disconnected",
    "session not found",
    "no session named",
    "session does not exist",
    "not running",
    "preempt",
    "reclaimed",
    "terminated",
    "expired",
    "connection closed",
    "broken pipe",
    "reset by peer",
    "runtime recycled",
)
_UNAVAILABLE_SIGNATURES = (
    "timed out",
    "timeout",
    "503",
    "502",
    "500",
    "temporarily unavailable",
    "try again",
    "connection refused",
    "network is unreachable",
    "temporary failure in name resolution",
)


def classify_colab_error(stderr: str, stdout: str = "") -> CapacityProviderFailureCode:
    """Map ``colab`` CLI output to a provider-neutral ``CapacityProviderFailureCode``."""

    combined = " ".join(f"{stderr} {stdout}".casefold().split())
    if not combined:
        return CapacityProviderFailureCode.PROVIDER_ERROR
    if any(sig in combined for sig in _CONFIG_SIGNATURES):
        return CapacityProviderFailureCode.CONFIGURATION
    if any(sig in combined for sig in _QUOTA_SIGNATURES):
        return CapacityProviderFailureCode.QUOTA_EXCEEDED
    if any(sig in combined for sig in _STOCKOUT_SIGNATURES):
        return CapacityProviderFailureCode.STOCKOUT
    if any(sig in combined for sig in _PREEMPTED_SIGNATURES):
        return CapacityProviderFailureCode.PREEMPTED
    if any(sig in combined for sig in _UNAVAILABLE_SIGNATURES):
        return CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
    return CapacityProviderFailureCode.PROVIDER_ERROR


@dataclass(frozen=True, slots=True)
class ColabCommandResult:
    """Captured stdout/stderr and exit code from one ``colab`` CLI invocation."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


class ColabCliError(CapacityProviderError):
    """Diagnostic raised when a ``google-colab-cli`` command fails."""

    def __init__(
        self,
        message: str,
        *,
        command: tuple[str, ...],
        returncode: int,
        stdout: str = "",
        stderr: str = "",
        code: CapacityProviderFailureCode | None = None,
        retryable: bool | None = None,
    ) -> None:
        resolved_code = code if code is not None else classify_colab_error(stderr, stdout)
        self.command = command
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        detail_parts = [message.strip()]
        snippet = (stderr or stdout).strip()
        if snippet:
            detail_parts.append(snippet[:600])
        super().__init__(": ".join(p for p in detail_parts if p), code=resolved_code, retryable=retryable)


class ColabCommandRunner(tp.Protocol):
    """Subprocess seam for invoking ``colab`` (injectable in unit tests)."""

    def run(
        self,
        args: tp.Sequence[str],
        *,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> ColabCommandResult: ...


class _SubprocessColabRunner:
    """Default ``shell=False`` subprocess runner for ``google-colab-cli``."""

    def run(
        self,
        args: tp.Sequence[str],
        *,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> ColabCommandResult:
        cmd = tuple(str(a) for a in args)
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                input=input_text,
            )
        except FileNotFoundError as exc:
            raise CapacityProviderError(
                f"google-colab-cli executable {cmd[0]!r} was not found; install it with "
                "`uv tool install google-colab-cli` (or `pip install google-colab-cli`) or pass `colab_bin=...`",
                code=CapacityProviderFailureCode.CONFIGURATION,
                retryable=False,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise CapacityProviderError(
                f"colab command timed out after {timeout_s}s: {' '.join(cmd[:4])}",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                retryable=True,
            ) from exc
        return ColabCommandResult(args=cmd, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


class ColabCliRuntime:
    """Safe, state-isolated adapter over ``google-colab-cli`` (``colab``)."""

    def __init__(
        self,
        *,
        colab_bin: str | None = None,
        auth: ColabAuthMode = "oauth2",
        state_dir: str | os.PathLike[str] | None = None,
        runner: ColabCommandRunner | None = None,
        default_timeout_s: float = 300.0,
    ) -> None:
        if auth not in COLAB_AUTH_MODES:
            raise ValueError(f"Colab auth mode must be one of {', '.join(COLAB_AUTH_MODES)}, got {auth!r}")
        if colab_bin is not None:
            if not isinstance(colab_bin, str) or not colab_bin.strip():
                raise ValueError("colab_bin must be a non-empty string when set")
            colab_bin = colab_bin.strip()
        if default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be positive")
        self._explicit_bin = colab_bin
        self.auth: ColabAuthMode = auth
        self.state_dir = (
            Path(state_dir).expanduser()
            if state_dir is not None
            else Path.home() / ".local" / "state" / "eyvan" / "colab"
        )
        self.config_path = self.state_dir / "colab-sessions.json"
        self._runner: ColabCommandRunner = runner if runner is not None else _SubprocessColabRunner()
        self.default_timeout_s = float(default_timeout_s)

    def resolve_binary(self) -> str:
        """Resolve the ``colab`` executable path without invoking a shell."""

        if self._explicit_bin is not None:
            return self._explicit_bin
        if found := shutil.which("colab"):
            return found
        return "colab"

    def _base_cmd(self) -> tuple[str, ...]:
        _ensure_private_dir(self.state_dir)
        return (self.resolve_binary(), "--auth", self.auth, "--config", str(self.config_path))

    def _exec(
        self,
        subcommand: tp.Sequence[str],
        *,
        action: str,
        check: bool = True,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> ColabCommandResult:
        cmd = (*self._base_cmd(), *subcommand)
        result = self._runner.run(
            cmd,
            timeout_s=self.default_timeout_s if timeout_s is None else timeout_s,
            input_text=input_text,
        )
        if check and result.returncode != 0:
            raise ColabCliError(
                f"colab {action} failed (exit {result.returncode})",
                command=cmd,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        return result

    def new_session(
        self,
        session: str,
        *,
        accelerator: str | ColabAccelerator | COLAB_GPUS | COLAB_TPUS = ColabAccelerator.T4,
        timeout_s: float | None = None,
    ) -> tuple[str, ColabAcceleratorKind]:
        """Provision a fresh Colab runtime under ``session`` and return ``(canonical_accelerator, kind)``."""

        session_name = validate_colab_session_name(session)
        canonical, kind = normalize_colab_accelerator(accelerator)
        args: list[str] = ["new", "-s", session_name]
        if kind == "gpu":
            args.extend(["--gpu", canonical])
        elif kind == "tpu":
            args.extend(["--tpu", canonical])
        self._exec(args, action=f"new -s {session_name}", timeout_s=timeout_s)
        return canonical, kind

    def stop_session(
        self,
        session: str,
        *,
        missing_ok: bool = True,
        timeout_s: float | None = None,
    ) -> bool:
        """Stop and release a Colab session; returns ``False`` if already absent when ``missing_ok=True``."""

        session_name = validate_colab_session_name(session)
        result = self._exec(
            ("stop", "-s", session_name),
            action=f"stop -s {session_name}",
            check=False,
            timeout_s=timeout_s,
        )
        if result.returncode == 0:
            return True
        code = classify_colab_error(result.stderr, result.stdout)
        if missing_ok and code is CapacityProviderFailureCode.PREEMPTED:
            return False
        raise ColabCliError(
            f"colab stop -s {session_name} failed (exit {result.returncode})",
            command=result.args,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            code=code,
        )

    def upload(
        self,
        session: str,
        local_path: str | os.PathLike[str],
        remote_path: str,
        *,
        recursive: bool = False,
        timeout_s: float | None = None,
    ) -> None:
        """Upload a local file or directory into a Colab session."""

        session_name = validate_colab_session_name(session)
        target = validate_colab_remote_path(remote_path)
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"cannot upload missing local path: {src}")
        args: list[str] = ["upload", "-s", session_name]
        if recursive:
            args.append("-r")
        args.extend([str(src), target])
        self._exec(args, action=f"upload -s {session_name}", timeout_s=timeout_s)

    def download(
        self,
        session: str,
        remote_path: str,
        local_path: str | os.PathLike[str],
        *,
        recursive: bool = False,
        timeout_s: float | None = None,
    ) -> Path:
        """Download a file or directory from a Colab session to ``local_path``."""

        session_name = validate_colab_session_name(session)
        source = validate_colab_remote_path(remote_path)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        args: list[str] = ["download", "-s", session_name]
        if recursive:
            args.append("-r")
        args.extend([source, str(dst)])
        self._exec(args, action=f"download -s {session_name}", timeout_s=timeout_s)
        return dst

    def install_packages(
        self,
        session: str,
        packages: tp.Sequence[str],
        *,
        timeout_s: float | None = None,
    ) -> ColabCommandResult | None:
        """Install Python packages into the Colab runtime via ``colab install``."""

        session_name = validate_colab_session_name(session)
        validated = validate_colab_packages(packages)
        if not validated:
            return None
        return self._exec(
            ("install", "-s", session_name, *validated),
            action=f"install -s {session_name}",
            timeout_s=timeout_s,
        )

    def auth_gcp(self, session: str, *, timeout_s: float | None = None) -> None:
        """Forward GCP credentials into the Colab runtime via ``colab auth``."""

        session_name = validate_colab_session_name(session)
        self._exec(("auth", "-s", session_name), action=f"auth -s {session_name}", timeout_s=timeout_s)

    def ssh_run(
        self,
        session: str,
        command: tp.Sequence[str] | str,
        *,
        check: bool = True,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> ColabCommandResult:
        """Run a one-shot command inside the Colab runtime via ``colab ssh -s NAME -- ...``."""

        session_name = validate_colab_session_name(session)
        if isinstance(command, str):
            argv: tuple[str, ...] = ("/bin/sh", "-c", command)
        else:
            argv = tuple(str(part) for part in command)
            if not argv:
                raise ValueError("Colab ssh command must be non-empty")
        return self._exec(
            ("ssh", "-s", session_name, "--", *argv),
            action=f"ssh -s {session_name}",
            check=check,
            timeout_s=timeout_s,
            input_text=input_text,
        )

    def probe_session(
        self,
        session: str,
        *,
        timeout_s: float = 20.0,
    ) -> tuple[bool, CapacityProviderFailureCode | None, str]:
        """Check whether ``session`` is alive and responsive over ``colab ssh``."""

        session_name = validate_colab_session_name(session)
        try:
            result = self.ssh_run(
                session_name,
                ("/bin/sh", "-c", "printf eyvan-colab-ok"),
                check=False,
                timeout_s=timeout_s,
            )
        except CapacityProviderError as exc:
            return False, exc.code, exc.diagnostic
        if result.returncode == 0 and "eyvan-colab-ok" in result.stdout:
            return True, None, "Colab session is reachable"
        code = classify_colab_error(result.stderr, result.stdout)
        detail = (result.stderr or result.stdout or f"probe exited with code {result.returncode}").strip()
        return False, code, detail[:400]


__all__ = (
    "COLAB_AUTH_MODES",
    "COLAB_GPUS",
    "COLAB_TPUS",
    "ColabAccelerator",
    "ColabAcceleratorKind",
    "ColabAuthMode",
    "ColabCliError",
    "ColabCliRuntime",
    "ColabCommandResult",
    "ColabCommandRunner",
    "classify_colab_error",
    "format_colab_endpoint",
    "normalize_colab_accelerator",
    "parse_colab_endpoint",
    "validate_colab_packages",
    "validate_colab_remote_path",
    "validate_colab_session_name",
)
