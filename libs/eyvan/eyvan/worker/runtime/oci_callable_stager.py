# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stage the dependency-light callable and command wrappers into OCI workload mounts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from eyvan._internal import plane_tls, workspace
from eyvan.storage import _region_guard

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

_OCI_SITECUSTOMIZE_SOURCE = '''# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Auto-arm Eyvan's cross-region GCS guard for OCI workload Python processes."""

from __future__ import annotations

import os
import sys

_policy = (os.environ.get('EYVAN_CROSS_REGION_POLICY') or '').strip().lower()
if _policy in {'warn', 'ban'}:
    try:
        import eyvan_region_guard
    except Exception as _exc:
        if _policy == 'ban':
            sys.stderr.write(
                'EYVAN_CROSS_REGION_TRANSFER_BANNED: cross-region guard module unavailable in OCI runtime: '
                f'{_exc}\\n'
            )
            sys.stderr.flush()
            if (os.environ.get('EYVAN_CROSS_REGION_KILL') or '').strip().lower() in {'1', 'true', 'yes', 'on'}:
                os._exit(95)
            raise
    else:
        eyvan_region_guard.arm_cross_region_guard_from_environment()
'''


def _stage_bytes(contents: bytes, destination: Path) -> None:
    try:
        if destination.is_file() and destination.read_bytes() == contents:
            destination.chmod(0o644)
            return
    except OSError as exc:
        raise RuntimeError(f"could not inspect OCI callable runtime file {destination}: {exc}") from exc
    descriptor: int | None = None
    tmp_path: Path | None = None
    try:
        descriptor, raw_tmp = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.")
        tmp_path = Path(raw_tmp)
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = None
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, destination)
    except OSError as exc:
        raise RuntimeError(f"could not stage OCI callable runtime file at {destination}: {exc}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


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
            contents = source.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"could not read OCI callable runtime source {source}: {exc}") from exc
        _stage_bytes(contents, dest / name)
    _stage_bytes(_OCI_SITECUSTOMIZE_SOURCE.encode("utf-8"), dest / OCI_SITECUSTOMIZE_FILENAME)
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
