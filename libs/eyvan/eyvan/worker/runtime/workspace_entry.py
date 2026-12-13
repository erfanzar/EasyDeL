# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Materialize a verified workspace bundle into a private directory, then exec the workload."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import shutil
import sys
import tempfile
import typing as tp
import urllib.parse
import urllib.request
from pathlib import Path

if __package__:
    from eyvan._internal.plane_tls import control_plane_urlopen_options
else:  # staged standalone copy in the OCI bridge mount
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plane_tls import control_plane_urlopen_options  # type: ignore[import-not-found,no-redef]

DEFAULT_WORKSPACE_DIRNAME = ".eyvan-workspace"
COMPLETE_MARKER = ".eyvan-extraction-complete"
_METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"


def _fetch(uri: str, *, token: str | None) -> bytes:
    if "://" not in uri or uri.startswith("file://"):
        return Path(uri.removeprefix("file://")).read_bytes()
    if uri.startswith("gs://"):
        bucket, sep, obj = uri.removeprefix("gs://").partition("/")
        if not sep or not bucket or not obj:
            raise ValueError(f"invalid GCS workspace URI: {uri}")
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            urllib.request.Request(_METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"}), timeout=10
        ) as resp:
            if resp.headers.get("Metadata-Flavor", "") != "Google":
                raise RuntimeError("the metadata token reply did not identify itself as the Google metadata service")
            access_token = json.loads(resp.read().decode("utf-8"))["access_token"]
        url = (
            "https://storage.googleapis.com/storage/v1/b/"
            f"{urllib.parse.quote(bucket, safe='')}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        )
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"}), timeout=60
        ) as resp:
            return tp.cast(bytes, resp.read())
    if not uri.startswith(("http://", "https://")):
        raise ValueError(f"unsupported workspace URI scheme: {uri}")
    req = urllib.request.Request(uri, headers={"X-Eyvan-Artifact-Token": token} if token else {})
    with urllib.request.urlopen(req, **control_plane_urlopen_options()) as resp:
        return tp.cast(bytes, resp.read())


def _workspace_mod() -> tp.Any:
    if __package__:
        from eyvan._internal import workspace as mod

        return mod
    import workspace as mod  # type: ignore[import-not-found,no-redef]

    return mod


def materialize(payload: bytes, *, sha256: str, signature: str | None, signing_key: bytes | None, base: Path) -> Path:
    """Verify and unpack a bundle into a unique private directory under ``base``."""
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, sha256):
        raise ValueError("workspace bundle does not match its content-addressed digest")
    if signing_key is not None:
        expected = hmac.new(signing_key, payload, hashlib.sha256).hexdigest()
        if signature is None or not hmac.compare_digest(expected, signature):
            raise ValueError("workspace bundle signature mismatch")
    ws = _workspace_mod()
    ws.create_private_directory(base)
    destination = Path(tempfile.mkdtemp(dir=base, prefix=f"{digest[:12]}-"))
    try:
        ws.extract_workspace(payload, destination)
        (destination / COMPLETE_MARKER).write_text(digest, encoding="utf-8")
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def _default_workspace_base() -> Path:
    if configured := os.environ.get("EYVAN_WORKSPACE_DIR"):
        return Path(configured)
    if agent_state := os.environ.get("EYVAN_AGENT_STATE_DIR"):
        return Path(agent_state).expanduser() / "workspaces"
    if home := os.environ.get("HOME"):
        candidate = probe = Path(home).expanduser() / ".eyvan" / "workspaces"
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if probe.is_dir() and os.access(probe, os.W_OK | os.X_OK):
            return candidate
    return Path.cwd() / DEFAULT_WORKSPACE_DIRNAME


def main(argv: tp.Sequence[str] | None = None) -> int:
    """Materialize the workspace bundle, prepend discovered Python paths, and exec the command."""
    parser = argparse.ArgumentParser(prog="eyvan-workspace-entry")
    for flag, kw in (
        ("--workspace-uri", {}),
        ("--workspace-uri-env", {}),
        ("--workspace-token-env", {}),
        ("--workspace-sha256", {"required": True}),
        ("--workspace-signature", {}),
        ("command", {"nargs": argparse.REMAINDER}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = list(args.command[1:] if args.command and args.command[0] == "--" else args.command)
    if not command:
        parser.error("a command to execute is required")
    uri = os.environ.get(args.workspace_uri_env) if args.workspace_uri_env else args.workspace_uri
    token = os.environ.get(args.workspace_token_env) if args.workspace_token_env else None
    if not uri:
        parser.error("a workspace URI is required")
    raw_key = os.environ.get("EYVAN_CALLABLE_SIGNING_KEY")
    workspace = materialize(
        _fetch(uri, token=token),
        sha256=args.workspace_sha256,
        signature=args.workspace_signature,
        signing_key=raw_key.encode() if raw_key else None,
        base=_default_workspace_base(),
    )
    ws = _workspace_mod()
    os.environ["PYTHONPATH"] = ws.prepend_pythonpath(
        ws.discover_workspace_python_paths(workspace), os.environ.get("PYTHONPATH")
    )
    os.chdir(workspace)
    os.execvp(command[0], command)
    raise AssertionError("execvp returned")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
