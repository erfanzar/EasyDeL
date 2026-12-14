# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only local configuration for Eyvan's native GCP runtime."""

from __future__ import annotations

import hmac
import json
import re
import secrets
import typing as tp
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.owner_only_store import OwnerOnlyFileStore
from eyvan.capacity.providers._common import normalize_content_addressed_gcs_uri, parse_gcs_uri
from eyvan.capacity.providers.gcp.runtime.binary_bootstrap import (
    NativeWorkerBinaryError,
    normalize_native_worker_binary_uri,
)

DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH = Path("~/.eyvan/gcp-native-runtime.json")
DEFAULT_GCP_NATIVE_FLEET_STATE_PATH = Path("~/.eyvan/gcp-native-fleet-state.json")
GCP_NATIVE_RUNTIME_PROFILE_SCHEMA = "eyvan.gcp-native-runtime-profile"
GCP_NATIVE_RUNTIME_PROFILE_VERSION = 1

_GCP_PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_WHEEL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_WHEEL_FILENAME = re.compile(
    r"^(?P<distribution>[A-Za-z0-9]+(?:[A-Za-z0-9_.]*[A-Za-z0-9])?)-"
    r"(?P<version>[A-Za-z0-9]+(?:[A-Za-z0-9_.!+]*[A-Za-z0-9])?)"
    r"(?:-(?P<build>[0-9][A-Za-z0-9_]*))?-"
    r"(?P<python_tag>[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)-"
    r"(?P<abi_tag>[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)-"
    r"(?P<platform_tag>[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\.whl$"
)
_PROFILE_KEYS = frozenset(
    {
        "schema",
        "version",
        "project_id",
        "artifact_root_uri",
        "agent_shared_secret",
        "native_worker_root_secret",
        "native_worker_wheel_uri",
        "native_worker_binary_uri",
    }
)
_MAX_PROFILE_BYTES = 64 * 1024
_SECRET_BYTES = 32


class GcpNativeRuntimeProfileError(ValueError):
    """A native GCP runtime profile is invalid, unsafe, or cannot be persisted."""


def _normalize_profile_uris(
    project_id: str, artifact_root_uri: str, wheel_uri: str | None, binary_uri: str | None
) -> tuple[str, str, str | None, str | None]:
    proj = _validate_project_id(project_id)
    root = _normalize_artifact_root_uri(artifact_root_uri)
    wheel = _normalize_native_worker_wheel_uri(wheel_uri, artifact_root_uri=root)
    try:
        binary = normalize_native_worker_binary_uri(binary_uri, artifact_root_uri=root)
    except NativeWorkerBinaryError as exc:
        raise GcpNativeRuntimeProfileError(str(exc)) from exc
    return proj, root, wheel, binary


@dataclass(frozen=True, slots=True)
class GcpNativeRuntimeProfile:
    project_id: str
    artifact_root_uri: str
    agent_shared_secret: str = field(repr=False)
    native_worker_root_secret: str = field(repr=False)
    native_worker_wheel_uri: str | None = None
    native_worker_binary_uri: str | None = None
    version: int = GCP_NATIVE_RUNTIME_PROFILE_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version != GCP_NATIVE_RUNTIME_PROFILE_VERSION
        ):
            raise GcpNativeRuntimeProfileError(
                f"native GCP runtime profile version must be {GCP_NATIVE_RUNTIME_PROFILE_VERSION}"
            )
        proj, root, wheel, binary = _normalize_profile_uris(
            self.project_id, self.artifact_root_uri, self.native_worker_wheel_uri, self.native_worker_binary_uri
        )
        for attr, val in (
            ("project_id", proj),
            ("artifact_root_uri", root),
            ("agent_shared_secret", _validate_secret(self.agent_shared_secret, "agent shared secret")),
            ("native_worker_root_secret", _validate_secret(self.native_worker_root_secret, "native worker root secret")),
            ("native_worker_wheel_uri", wheel),
            ("native_worker_binary_uri", binary),
        ):
            object.__setattr__(self, attr, val)
        if self.agent_shared_secret == self.native_worker_root_secret:
            raise GcpNativeRuntimeProfileError("agent and native worker secrets must be distinct")

    def as_document(self) -> JsonObject:
        doc: JsonObject = {
            "schema": GCP_NATIVE_RUNTIME_PROFILE_SCHEMA,
            "version": self.version,
            "project_id": self.project_id,
            "artifact_root_uri": self.artifact_root_uri,
            "agent_shared_secret": self.agent_shared_secret,
            "native_worker_root_secret": self.native_worker_root_secret,
            "native_worker_wheel_uri": self.native_worker_wheel_uri,
        }
        if self.native_worker_binary_uri is not None:
            doc["native_worker_binary_uri"] = self.native_worker_binary_uri
        return doc

    @property
    def fleet_state_uri(self) -> str:
        return f"{self.artifact_root_uri}/control-plane/fleet-state.json"

    @property
    def native_worker_public_ingress_tag(self) -> str:
        msg = f"eyvan-native-worker-ingress:v1:{self.project_id}".encode()
        return f"eyvan-nw-{hmac.new(self.native_worker_root_secret.encode(), msg, sha256).hexdigest()[:24]}"

    @classmethod
    def from_document(cls, document: JsonObject) -> GcpNativeRuntimeProfile:
        if unexpected := sorted(set(document) - _PROFILE_KEYS):
            raise GcpNativeRuntimeProfileError(
                f"native GCP runtime profile contains unsupported field(s): {', '.join(unexpected)}"
            )
        if _doc_str(document, "schema") != GCP_NATIVE_RUNTIME_PROFILE_SCHEMA:
            raise GcpNativeRuntimeProfileError(
                f"native GCP runtime profile schema must be {GCP_NATIVE_RUNTIME_PROFILE_SCHEMA!r}"
            )
        if isinstance(ver := document.get("version"), bool) or not isinstance(ver, int):
            raise GcpNativeRuntimeProfileError("native GCP runtime profile version must be an integer")
        return cls(
            project_id=_doc_str(document, "project_id"),
            artifact_root_uri=_doc_str(document, "artifact_root_uri"),
            agent_shared_secret=_doc_str(document, "agent_shared_secret"),
            native_worker_root_secret=_doc_str(document, "native_worker_root_secret"),
            native_worker_wheel_uri=_doc_str(document, "native_worker_wheel_uri", optional=True),
            native_worker_binary_uri=_doc_str(document, "native_worker_binary_uri", optional=True),
            version=ver,
        )


class GcpNativeRuntimeProfileStore:
    def __init__(self, path: Path | str = DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH):
        self._store = OwnerOnlyFileStore(
            path,
            error_type=GcpNativeRuntimeProfileError,
            file_label="native GCP runtime profile",
            directory_label="native GCP runtime profile directory",
            max_bytes=_MAX_PROFILE_BYTES,
            temp_suffix=".tmp",
        )
        self.path = self._store.path

    def load(self) -> GcpNativeRuntimeProfile:
        try:
            decoded = json.loads(self._store.read_bytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GcpNativeRuntimeProfileError(
                f"could not decode native GCP runtime profile {self.path}: {exc}"
            ) from exc
        if not is_json_object(decoded):
            raise GcpNativeRuntimeProfileError(f"native GCP runtime profile {self.path} must be a JSON object")
        return GcpNativeRuntimeProfile.from_document(decoded)

    def save(self, profile: GcpNativeRuntimeProfile) -> Path:
        if not isinstance(profile, GcpNativeRuntimeProfile):
            raise GcpNativeRuntimeProfileError("native GCP runtime profile store requires a GcpNativeRuntimeProfile")
        self._store.prepare_parent_directory()
        self._store.validate_existing_file_if_present()
        self._store.replace_atomically(_encode_profile(profile))
        return self.path

    def create(
        self,
        *,
        project_id: str,
        artifact_root_uri: str,
        native_worker_wheel_uri: str | None = None,
        native_worker_binary_uri: str | None = None,
    ) -> GcpNativeRuntimeProfile:
        agent_sec = secrets.token_urlsafe(_SECRET_BYTES)
        while (worker_sec := secrets.token_urlsafe(_SECRET_BYTES)) == agent_sec:
            pass
        profile = GcpNativeRuntimeProfile(
            project_id, artifact_root_uri, agent_sec, worker_sec, native_worker_wheel_uri, native_worker_binary_uri
        )
        self._store.prepare_parent_directory()
        self._store.create_exclusive(_encode_profile(profile), validate_on_exists=True)
        return profile

    def load_or_create(
        self,
        *,
        project_id: str,
        artifact_root_uri: str,
        native_worker_wheel_uri: str | None = None,
        native_worker_binary_uri: str | None = None,
    ) -> GcpNativeRuntimeProfile:
        norm_proj, norm_root, norm_wheel, norm_bin = _normalize_profile_uris(
            project_id, artifact_root_uri, native_worker_wheel_uri, native_worker_binary_uri
        )
        try:
            existing = self.load()
        except FileNotFoundError:
            try:
                return self.create(
                    project_id=norm_proj,
                    artifact_root_uri=norm_root,
                    native_worker_wheel_uri=norm_wheel,
                    native_worker_binary_uri=norm_bin,
                )
            except FileExistsError:
                existing = self.load()
        if (
            existing.project_id != norm_proj
            or existing.artifact_root_uri != norm_root
            or (norm_wheel is not None and existing.native_worker_wheel_uri != norm_wheel)
            or (norm_bin is not None and existing.native_worker_binary_uri != norm_bin)
        ):
            raise GcpNativeRuntimeProfileError(
                "existing native GCP runtime profile does not match the requested project, "
                "artifact root, or worker wheel"
            )
        return existing


def default_artifact_root_uri(project_id: str) -> str:
    return f"gs://eyvan-{_validate_project_id(project_id)}"


def _validate_project_id(value: str) -> str:
    if not isinstance(value, str) or not _GCP_PROJECT_ID.fullmatch(value):
        raise GcpNativeRuntimeProfileError(
            "GCP project ID must be 6-30 lowercase letters, digits, or hyphens; it must start with a letter"
        )
    return value


def _validate_secret(value: str, name: str) -> str:
    if not isinstance(value, str) or value != value.strip() or not value.isascii() or "\x00" in value or len(value) < 32:
        raise GcpNativeRuntimeProfileError(
            f"native GCP runtime {name} must be an ASCII secret of at least 32 characters"
        )
    return value


def _normalize_artifact_root_uri(value: str) -> str:
    bucket, path = parse_gcs_uri(value, field_name="artifact root", error_cls=GcpNativeRuntimeProfileError)
    return f"gs://{bucket}" if path is None else f"gs://{bucket}/{path}"


def validate_native_worker_wheel_filename(value: str) -> str:
    if (
        not isinstance(value, str)
        or value != value.strip()
        or not value.isascii()
        or any(c in value for c in ("\x00", "/", "\\"))
        or _WHEEL_FILENAME.fullmatch(value) is None
    ):
        raise GcpNativeRuntimeProfileError("native worker package must end with a concrete PEP 427 wheel filename")
    return value


def _validate_wheel_sha256(value: str) -> str:
    if _WHEEL_SHA256.fullmatch(value) is None:
        raise GcpNativeRuntimeProfileError("native worker package must use a lowercase SHA-256 directory")
    return value


def _normalize_native_worker_wheel_uri(value: str | None, *, artifact_root_uri: str) -> str | None:
    return normalize_content_addressed_gcs_uri(
        value,
        artifact_root_uri=artifact_root_uri,
        subdir="wheels",
        label="native worker package",
        layout_hint="artifact-root/runtime/wheels/<sha256>/<wheel filename>.whl",
        error_cls=GcpNativeRuntimeProfileError,
        validate_sha256=_validate_wheel_sha256,
        validate_filename=validate_native_worker_wheel_filename,
        strict_bucket_dots=True,
    )


def _doc_str(document: JsonObject, name: str, *, optional: bool = False) -> tp.Any:
    if (value := document.get(name)) is None and optional:
        return None
    if not isinstance(value, str):
        raise GcpNativeRuntimeProfileError(
            f"native GCP runtime profile field {name!r} must be {'a string or null' if optional else 'a string'}"
        )
    return value


def _encode_profile(profile: GcpNativeRuntimeProfile) -> bytes:
    return (json.dumps(profile.as_document(), indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


__all__ = (
    "DEFAULT_GCP_NATIVE_FLEET_STATE_PATH",
    "DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH",
    "GCP_NATIVE_RUNTIME_PROFILE_SCHEMA",
    "GCP_NATIVE_RUNTIME_PROFILE_VERSION",
    "GcpNativeRuntimeProfile",
    "GcpNativeRuntimeProfileError",
    "GcpNativeRuntimeProfileStore",
    "default_artifact_root_uri",
    "validate_native_worker_wheel_filename",
)
