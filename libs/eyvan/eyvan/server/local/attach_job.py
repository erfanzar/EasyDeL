# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Disk-backed, restart-independent local ``eyvan gcp connect`` jobs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import typing as tp
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eyvan._internal.ssh import SshDestination
from eyvan._internal.subprocess_env import provider_cli_env
from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.fleet_config import validate_fleet_name
from eyvan.capacity.providers.gcp.tpu_nodes import GCLOUD_ACCOUNT_PATTERN, validate_node_name
from eyvan.server.local.daemon import require_owned_directory
from eyvan.server.local.profile import owner_only_store

JOB_ID_PATTERN, MAX_DOCUMENT_BYTES = r"^[0-9a-f]{32}$", 4 * 1024 * 1024


class AttachmentRequest(BaseModel):
    """Closed, credential-free inputs accepted by the attachment CLI."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=320)
    kind: tp.Literal["ssh", "tpu"] = "ssh"
    fleet: str | None = Field(default=None, max_length=63)
    project: str | None = Field(default=None, max_length=63)
    zone: str | None = Field(default=None, max_length=63)
    account: str | None = Field(default=None, max_length=320, pattern=GCLOUD_ACCOUNT_PATTERN)

    @model_validator(mode="after")
    def validate_options(self) -> AttachmentRequest:
        if self.target != self.target.strip() or any(ord(c) < 32 for c in self.target):
            raise ValueError("target must be trimmed and contain no control characters")
        if self.kind == "ssh":
            SshDestination.parse(self.target)
        else:
            try:
                validate_node_name(self.target)
            except ValueError:
                raise ValueError("invalid TPU name") from None
        if self.fleet is not None:
            validate_fleet_name(self.fleet)
        if self.account is not None:
            if self.kind != "tpu" or self.project is None:
                raise ValueError("account requires a TPU attachment with an explicit project")
            local, domain = self.account.split("@")
            bad_domain = any(not 1 <= len(label) <= 63 or label != label.strip("-") for label in domain.split("."))
            if local.endswith(".") or ".." in local or bad_domain:
                raise ValueError("invalid GCP account email")
        for val, pat, msg in (
            (self.project, r"[a-z][a-z0-9-]{4,28}[a-z0-9]", "invalid GCP project ID"),
            (self.zone, r"[a-z]+[0-9]?-[a-z]+[0-9]+-[a-z][a-z0-9]*", "invalid GCP zone"),
        ):
            if val is not None and not re.fullmatch(pat, val):
                raise ValueError(msg)
        return self


def _private_dir(path: Path) -> None:
    create_private_directory(path)
    require_owned_directory(
        path, error_type=ValueError, message="attachment state must be an owner-only directory, not a symlink"
    )


def _write(path: Path, payload: dict[str, tp.Any]) -> None:
    s = owner_only_store(path, OSError, "attachment state", MAX_DOCUMENT_BYTES, directory_label="attachment state")
    s.replace_atomically(json.dumps(payload).encode("utf-8"))


def _read(path: Path, *, optional: bool = False) -> dict[str, tp.Any] | None:
    try:
        s = owner_only_store(
            path, ValueError, "attachment state", MAX_DOCUMENT_BYTES, directory_label="attachment state"
        )
        value = json.loads(s.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        if optional:
            return None
        raise
    if not isinstance(value, dict):
        raise ValueError("attachment CLI returned invalid JSON")
    return value


def cli_environment() -> dict[str, str]:
    env = provider_cli_env()
    env.pop("EYVAN_TOKEN", None)
    return env


def cli_argv(payload: dict[str, tp.Any], *, dry_run: bool = False) -> list[str]:
    req = AttachmentRequest.model_validate(payload["request"])
    argv = [sys.executable, "-m", "eyvan.sdk.cli", "--url", payload["url"], "--user", payload["user"]]
    argv += ["--role", "fleet_admin", "gcp", "connect", f"--{req.kind}", req.target]
    for opt in ("fleet", "project", "zone", "account"):
        if (val := getattr(req, opt)) is not None:
            argv += [f"--{opt}", val]
    return [*argv, "--json", *(("--dry-run",) if dry_run else ())]


def cli_error(progress: list[str], fallback: str) -> str:
    return next((ln[6:].strip()[:2000] for ln in reversed(progress) if ln.startswith("Error:")), fallback)


def run_plan(payload: dict[str, tp.Any]) -> dict[str, tp.Any]:
    kw: dict[str, tp.Any] = {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True, "timeout": 120}
    res = subprocess.run(cli_argv(payload, dry_run=True), env=cli_environment(), **kw)
    if res.returncode:
        raise ValueError(cli_error(res.stderr.splitlines(), "Attachment preview failed; check local SSH access."))
    try:
        plan = json.loads(res.stdout)
        if not isinstance(plan, dict) or not isinstance(plan.get("fleet"), str) or plan.get("dry_run") is not True:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("Attachment CLI returned invalid JSON for the preview.") from None
    return plan


class AttachmentJobs:
    """Read and launch owner-only jobs independently of any application instance."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory or Path.home() / ".eyvan" / "attachments"

    def start(self, payload: dict[str, tp.Any]) -> dict[str, tp.Any]:
        _private_dir(self.directory)
        job_id = uuid.uuid4().hex
        directory = self.directory / job_id
        directory.mkdir(mode=0o700)
        _write(directory / "request.json", {**payload, "id": job_id, "started_at": datetime.now(UTC).isoformat()})
        try:
            devnull = subprocess.DEVNULL
            cmd = [sys.executable, "-m", "eyvan.server.local.attach_job", str(directory)]
            proc = subprocess.Popen(
                cmd, stdin=devnull, stdout=devnull, stderr=devnull, start_new_session=True, env=cli_environment()
            )
            _write(directory / "runner.json", {"pid": proc.pid})
        except OSError:
            err = "Could not start the local attachment runner."
            _write(directory / "exit.json", {"code": 1, "finished_at": datetime.now(UTC).isoformat(), "error": err})
        return self.get(job_id)

    def get(self, job_id: str) -> dict[str, tp.Any]:
        if not re.fullmatch(JOB_ID_PATTERN, job_id):
            raise ValueError("invalid attachment ID")
        directory = self.directory / job_id
        if not directory.exists():
            raise FileNotFoundError(job_id)
        _private_dir(directory)
        req = _read(directory / "request.json")
        assert req is not None
        try:
            with os.fdopen(os.open(directory / "progress.log", os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 65536))
                progress = stream.read().decode("utf-8", errors="replace").splitlines()[-300:]
        except FileNotFoundError:
            progress = []
        status, result, error, finished_at = "running", None, None, None
        if (done := _read(directory / "exit.json", optional=True)) is not None:
            finished_at = done["finished_at"]
            if done["code"] == 0:
                try:
                    result, status = _read(directory / "result.json"), "succeeded"
                except (OSError, ValueError):
                    status, error = "failed", "Attachment CLI returned invalid JSON; check the fleet inventory."
            else:
                status = "failed"
                error = done.get("error") or cli_error(progress, "Attachment failed; check local SSH access.")
        elif (runner := _read(directory / "runner.json", optional=True)) is not None:
            try:
                os.kill(runner["pid"], 0)
            except ProcessLookupError:
                status = "failed"
                error = "Attachment runner stopped unexpectedly; check the fleet inventory before retrying."
        return {
            "id": job_id,
            "target": req["request"]["target"],
            "status": status,
            "progress": progress,
            "result": result,
            "error": error,
            "started_at": req["started_at"],
            "finished_at": finished_at,
        }

    def recent(self, *, url: str) -> list[dict[str, tp.Any]]:
        if not self.directory.exists():
            return []
        _private_dir(self.directory)
        jobs = []
        for d in self.directory.iterdir():
            if not re.fullmatch(JOB_ID_PATTERN, d.name):
                continue
            try:
                if (req := _read(d / "request.json")) is not None and req["url"] == url:
                    jobs.append(self.get(d.name))
            except (OSError, ValueError, KeyError):
                pass
        return sorted(jobs, key=lambda job: job["started_at"], reverse=True)[:30]


def run_job(directory: Path) -> int:
    _private_dir(directory)
    payload, error = _read(directory / "request.json"), None
    assert payload is not None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with (
            os.fdopen(os.open(directory / "result.json", flags, 0o600), "w") as out,
            os.fdopen(os.open(directory / "progress.log", flags, 0o600), "w") as err,
        ):
            kw = {"stdin": subprocess.DEVNULL, "stdout": out, "stderr": err, "text": True, "env": cli_environment()}
            code = subprocess.run(cli_argv(payload), **kw).returncode
    except Exception:
        code, error = 1, "Local attachment runner failed; check the fleet inventory before retrying."
    _write(directory / "exit.json", {"code": code, "finished_at": datetime.now(UTC).isoformat(), "error": error})
    return code


if __name__ == "__main__":
    raise SystemExit(run_job(Path(sys.argv[1])))
