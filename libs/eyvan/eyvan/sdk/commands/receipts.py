# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Immutable, digest-verified receipts for hardware proof runs."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import socket
import subprocess
import sys
import tempfile
import typing as tp
from pathlib import Path

RECEIPT_SCHEMA = "eyvan.proof-receipt/1"
_REDACTED = "<redacted>"
_GIT_TIMEOUT_S = 10.0
_REDACTED_OPTIONS = frozenset(
    "--token --password --secret --value --value-file --token-file --bootstrap-token --api-key".split()
)


def __getattr__(name: str) -> tp.Any:
    if name == "build_identity":
        from eyvan._internal.build_identity import build_identity

        globals()[name] = build_identity
        return build_identity
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _fsync_dir(directory: Path, *, ignore_errors: bool = True) -> None:
    """Fsync a directory entry so atomic renames and links survive crashes."""
    try:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        if not ignore_errors:
            raise


def write_receipt_atomic(path: Path | str, receipt: tp.Mapping[str, object], *, replace_existing: bool = True) -> None:
    """Fsync and atomically publish one finite JSON receipt (replace or write-once hard-link)."""
    target = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        (os.replace if replace_existing else os.link)(tmp, target)
        _fsync_dir(target.parent)
    finally:
        tmp.unlink(missing_ok=True)


def canonical_digest(document: tp.Mapping[str, object]) -> str:
    """Return the SHA-256 digest of ``document`` under canonical compact JSON."""
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def criterion_identity(evaluator: tp.Callable[..., object]) -> dict[str, object]:
    """Return qualified name and source SHA-256 for a proof evaluator callable."""
    mod = getattr(evaluator, "__module__", "") or ""
    qname = getattr(evaluator, "__qualname__", None) or getattr(evaluator, "__name__", "<anonymous>")
    fn = f"{mod}.{qname}" if mod else qname
    try:
        raw = inspect.cleandoc(inspect.getsource(evaluator)).encode("utf-8")
        digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
        detail = ""
    except (OSError, TypeError) as err:
        digest = None
        detail = f"the criterion's source could not be read: {err}"
    return {"function": fn, "source_digest": digest, "source_detail": detail}


def redact_command(argv: tp.Sequence[str]) -> list[str]:
    """Return ``argv`` with credential option values replaced in both space and ``=`` forms."""
    out = []
    redact_next = False
    for arg in argv:
        name, sep, _ = arg.partition("=")
        out.append(_REDACTED if redact_next else f"{name}={_REDACTED}" if sep and name in _REDACTED_OPTIONS else arg)
        redact_next = not redact_next and arg in _REDACTED_OPTIONS
    return out


def git_identity(root: Path | None = None) -> dict[str, object]:
    """Describe the git commit and cleanliness of ``root`` (or this checkout), if applicable."""
    cwd = Path(root) if root is not None else Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=_GIT_TIMEOUT_S)
            return res.stdout.strip() if res.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    if git("rev-parse", "--is-inside-work-tree") != "true":
        return {"commit": None, "clean": None, "detail": "not run from a git checkout"}
    if (commit := git("rev-parse", "HEAD")) is None:
        return {"commit": None, "clean": None, "detail": "the checkout has no resolvable HEAD"}
    status = git("status", "--porcelain")
    detail = "" if status is not None else "the working tree state could not be read"
    return {"commit": commit, "clean": None if status is None else status == "", "detail": detail}


def file_evidence(path: Path | str) -> dict[str, object]:
    """Describe a retained JSON evidence file by path, byte size, and SHA-256 digest."""
    target = Path(path)
    with open(target, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        size = handle.tell()
    return {"path": str(target), "media_type": "application/json", "size_bytes": size, "sha256": f"sha256:{digest}"}


def unverified_dimensions(
    *,
    plane_build: tp.Mapping[str, object] | None,
    git: tp.Mapping[str, object],
    evidence: tp.Mapping[str, object] | None,
    fleet_builds: tp.Mapping[str, object] | None = None,
) -> list[str]:
    """Compute what a receipt does not establish from the run's observed metadata."""
    gaps: list[str] = []
    if plane_build is None:
        gaps.append(
            "the build of the control plane: it did not report one, so this receipt "
            "cannot say the plane polled is the build named here"
        )
    elif not plane_build.get("source_digest"):
        detail = plane_build.get("digest_detail") or "no reason given"
        gaps.append(f"the exact build of the control plane: it reported a version but no source digest ({detail})")
    if fleet_builds is None:
        gaps.append(
            "the build of the cell agent and the worker that ran the observed work; "
            "only the client and the control plane are identified here"
        )
    elif fleet_builds.get("in_agreement") is False:
        gaps.append(
            "nothing about agent builds can be assumed from this run: at least one cell agent "
            "was running different code than the control plane while it ran"
        )
    elif fleet_builds.get("in_agreement") is not True:
        counted = len(a) if isinstance(a := fleet_builds.get("agents"), list) else 0
        missed = len(u) if isinstance(u := fleet_builds.get("unreachable"), list) else 0
        gaps.append(
            f"whether the fleet's agents ran this build: {counted} answered and {missed} could not be reached, "
            "so nothing disagreed rather than everything agreeing"
        )
    if git.get("commit") is None:
        gaps.append(f"the candidate commit: {git.get('detail') or 'unknown'}")
    elif git.get("clean") is False:
        gaps.append("a released candidate: the working tree was dirty, so the build digest is the only identity")
    elif git.get("clean") is None:
        gaps.append("whether the checkout was clean: its working-tree state could not be read")
    if evidence is None:
        gaps.append("the raw observations: they were not retained, so only the composed checks can be re-read")
    gaps.append("cryptographic provenance: this receipt is unsigned and its digest detects editing, not forgery")
    return gaps


def build_proof_receipt(
    *,
    proof: str,
    verdict: str,
    exit_status: int,
    checks: tp.Sequence[tp.Mapping[str, object]],
    criterion: tp.Mapping[str, object],
    plane_url: str | None,
    plane_build: tp.Mapping[str, object] | None,
    plane_build_detail: str,
    started_at: str,
    completed_at: str,
    command: tp.Sequence[str],
    evidence: tp.Mapping[str, object] | None = None,
    git: tp.Mapping[str, object] | None = None,
    fleet_builds: tp.Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Assemble a proof receipt document including its covering ``receipt_digest``."""
    resolved_git = dict(git) if git is not None else git_identity()
    gaps = unverified_dimensions(plane_build=plane_build, git=resolved_git, evidence=evidence, fleet_builds=fleet_builds)
    pb = None if plane_build is None else dict(plane_build)
    doc: dict[str, object] = {"schema": RECEIPT_SCHEMA, "proof": proof, "verdict": verdict, "exit_status": exit_status}
    doc |= {"checks": [dict(c) for c in checks], "criterion": dict(criterion), "unverified": gaps, "signature": None}
    doc |= {"candidate": {"build": sys.modules[__name__].build_identity().as_dict(), "git": resolved_git}}
    doc |= {"plane": {"url": plane_url, "build": pb, "build_detail": plane_build_detail}}
    doc |= {"fleet": None if fleet_builds is None else dict(fleet_builds)}
    doc |= {"evidence": None if evidence is None else dict(evidence)}
    run_doc = {"started_at": started_at, "completed_at": completed_at, "command": redact_command(command)}
    doc["run"] = {**run_doc, "host": socket.gethostname()}
    doc["receipt_digest"] = canonical_digest(doc)
    return doc


def receipt_digest_matches(document: tp.Mapping[str, object]) -> bool | None:
    """Return whether ``document`` matches its ``receipt_digest``, or ``None`` if absent."""
    recorded = document.get("receipt_digest")
    if not isinstance(recorded, str) or not recorded:
        return None
    return canonical_digest({k: v for k, v in document.items() if k != "receipt_digest"}) == recorded


def read_receipt(path: Path | str) -> dict[str, object]:
    """Load and schema-validate one proof receipt JSON object."""
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    if not isinstance(doc, dict):
        raise ValueError("a receipt must be a JSON object")
    if (schema := doc.get("schema")) != RECEIPT_SCHEMA:
        raise ValueError(f"unknown receipt schema {schema!r}; this build reads {RECEIPT_SCHEMA}")
    return doc


__all__ = (
    "RECEIPT_SCHEMA",
    "build_proof_receipt",
    "canonical_digest",
    "criterion_identity",
    "file_evidence",
    "git_identity",
    "read_receipt",
    "receipt_digest_matches",
    "redact_command",
    "unverified_dimensions",
    "write_receipt_atomic",
)
