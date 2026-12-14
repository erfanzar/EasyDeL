# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage the dependency-light callable and command wrappers into OCI workload mounts."""

from __future__ import annotations

import os
from pathlib import Path

from eyvan._internal import plane_tls, workspace
from eyvan.storage import _region_guard
from eyvan.worker.runtime import _runtime_common as _rc

OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY = "/opt/eyvan-native/oci-callable-runner"
OCI_CALLABLE_RUNNER_FILENAME = "eyvan_oci_callable_worker.py"
OCI_CALLABLE_PROTOCOL_FILENAME = "callable_protocol.py"
OCI_WORKSPACE_FILENAME = "workspace.py"
OCI_HTTP_RETRY_FILENAME = "http_retry.py"
OCI_PLANE_TLS_FILENAME = "plane_tls.py"
OCI_REGION_GUARD_FILENAME = "eyvan_region_guard.py"
OCI_SITECUSTOMIZE_FILENAME = "sitecustomize.py"
OCI_DEPENDENCY_ENTRY_FILENAME = "dependency_entry.py"
OCI_WORKSPACE_ENTRY_FILENAME = "workspace_entry.py"


def _stage_text(contents: str, destination: Path) -> None:
    try:
        if destination.is_file() and destination.read_text(encoding="utf-8") == contents:
            destination.chmod(0o644)
            return
    except OSError as exc:
        raise RuntimeError(f"could not inspect OCI callable runtime file {destination}: {exc}") from exc
    try:
        _rc.atomic_write_text(
            destination, contents, dir_mode=0o755, file_mode=0o644, fsync_dir=False, durable_cleanup=False
        )
    except OSError as exc:
        raise RuntimeError(f"could not stage OCI callable runtime file at {destination}: {exc}") from exc


def stage_oci_callable_runner(directory: str | os.PathLike[str]) -> Path:
    """Stage the OCI runner, protocol, and stdlib wrappers without exposing host packages."""
    dest = Path(directory).expanduser()
    if not dest.is_absolute():
        raise ValueError("OCI callable runner directory must be absolute")
    try:
        dest.mkdir(parents=True, exist_ok=True, mode=0o755)
        dest.chmod(0o755)
    except OSError as exc:
        raise RuntimeError(f"could not create OCI callable runner directory {dest}: {exc}") from exc

    src_dir = Path(__file__).parent
    for source, name in (
        (src_dir / OCI_CALLABLE_PROTOCOL_FILENAME, OCI_CALLABLE_PROTOCOL_FILENAME),
        (src_dir / "oci_callable_runner.py", OCI_CALLABLE_RUNNER_FILENAME),
        (Path(workspace.__file__).resolve(), OCI_WORKSPACE_FILENAME),
        (src_dir / OCI_HTTP_RETRY_FILENAME, OCI_HTTP_RETRY_FILENAME),
        (Path(plane_tls.__file__).resolve(), OCI_PLANE_TLS_FILENAME),
        (Path(_region_guard.__file__).resolve(), OCI_REGION_GUARD_FILENAME),
        (src_dir / OCI_DEPENDENCY_ENTRY_FILENAME, OCI_DEPENDENCY_ENTRY_FILENAME),
        (src_dir / OCI_WORKSPACE_ENTRY_FILENAME, OCI_WORKSPACE_ENTRY_FILENAME),
    ):
        try:
            contents = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"could not read OCI callable runtime source {source}: {exc}") from exc
        _stage_text(contents, dest / name)
    _stage_text(_rc.render_region_guard_sitecustomize(oci=True), dest / OCI_SITECUSTOMIZE_FILENAME)
    return dest / OCI_CALLABLE_RUNNER_FILENAME


__all__ = (
    "OCI_CALLABLE_PROTOCOL_FILENAME",
    "OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY",
    "OCI_CALLABLE_RUNNER_FILENAME",
    "OCI_DEPENDENCY_ENTRY_FILENAME",
    "OCI_HTTP_RETRY_FILENAME",
    "OCI_PLANE_TLS_FILENAME",
    "OCI_REGION_GUARD_FILENAME",
    "OCI_SITECUSTOMIZE_FILENAME",
    "OCI_WORKSPACE_ENTRY_FILENAME",
    "stage_oci_callable_runner",
)
