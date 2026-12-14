# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded GCP preflight and immutable native-worker wheel staging."""

from __future__ import annotations

import re
import subprocess
import typing as tp
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from eyvan._internal.compat import StrEnum
from eyvan.capacity.providers._common import (
    default_bytes_gcloud_runner,
    failed_bytes_command_detail,
    hash_regular_file,
    invoke_bytes_runner,
    is_gcs_missing,
    stage_gcs_object_noclobber,
)
from eyvan.capacity.providers.gcp.runtime.binary_bootstrap import (
    GcpRuntimeBinaryDestinations,
    NativeWorkerBinaryError,
    NativeWorkerBinaryProvider,
    binary_destinations_for,
    stage_binary_to_gcs,
)
from eyvan.capacity.providers.gcp.runtime.profile import (
    GcpNativeRuntimeProfile,
    GcpNativeRuntimeProfileError,
    validate_native_worker_wheel_filename,
)

_WHEEL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_COMMAND_TIMEOUT_S = 60.0
_DEFAULT_MAX_WHEEL_BYTES = 512 * 1024 * 1024
DEFAULT_ARTIFACT_BUCKET_LOCATION = "us-central1"
_run_gcloud = default_bytes_gcloud_runner


class GcpRuntimeBootstrapStep(StrEnum):
    PROJECT_ACCESS = "project_access"
    STORAGE_ACCESS = "storage_access"
    STORAGE_ENSURE = "storage_ensure"
    TPU_ACCESS = "tpu_access"
    WHEEL_BUILD = "wheel_build"
    WHEEL_STAGE = "wheel_stage"
    BINARY_BUILD = "binary_build"
    BINARY_STAGE = "binary_stage"


class GcpRuntimeBootstrapError(RuntimeError):
    def __init__(self, step: GcpRuntimeBootstrapStep, detail: str):
        self.step = step
        self.detail = detail
        super().__init__(f"GCP native runtime {step.value.replace('_', ' ')} failed: {detail}")


class GcpRuntimePreflightError(GcpRuntimeBootstrapError): ...


class GcpRuntimeBucketEnsureError(GcpRuntimeBootstrapError): ...


class GcpRuntimeWheelBuildError(GcpRuntimeBootstrapError): ...


class GcpRuntimeWheelStageError(GcpRuntimeBootstrapError): ...


class GcpRuntimeBinaryBuildError(GcpRuntimeBootstrapError): ...


class GcpRuntimeBinaryStageError(GcpRuntimeBootstrapError): ...


class GcloudRunner(tp.Protocol):
    def __call__(
        self, args: tp.Sequence[str], *, check: bool, capture_output: bool, timeout: float
    ) -> subprocess.CompletedProcess[bytes]: ...


class NativeWorkerWheelBuilder(tp.Protocol):
    def build(self) -> Path: ...


@dataclass(frozen=True, slots=True)
class GcpRuntimeDestinations:
    artifact_bucket_uri: str
    fleet_state_uri: str
    native_worker_wheel_uri: str


@dataclass(frozen=True, slots=True)
class GcpRuntimePreflight:
    project_id: str
    artifact_bucket_uri: str
    fleet_state_uri: str
    checks: tuple[GcpRuntimeBootstrapStep, ...]


class GcpRuntimeBootstrap:
    """Prepare a native GCP profile without provisioning any TPU capacity."""

    def __init__(
        self,
        wheel_builder: NativeWorkerWheelBuilder,
        *,
        runner: GcloudRunner = _run_gcloud,
        command_timeout_s: float = _DEFAULT_COMMAND_TIMEOUT_S,
        max_wheel_bytes: int = _DEFAULT_MAX_WHEEL_BYTES,
        binary_provider: NativeWorkerBinaryProvider | None = None,
        max_binary_bytes: int = 256 * 1024 * 1024,
    ):
        if (
            isinstance(command_timeout_s, bool)
            or not isinstance(command_timeout_s, (int, float))
            or command_timeout_s <= 0
        ):
            raise ValueError("command_timeout_s must be a positive number")
        for name, val in (("max_wheel_bytes", max_wheel_bytes), ("max_binary_bytes", max_binary_bytes)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self._wheel_builder = wheel_builder
        self._binary_provider = binary_provider
        self._runner = runner
        self.command_timeout_s = float(command_timeout_s)
        self.max_wheel_bytes = max_wheel_bytes
        self.max_binary_bytes = max_binary_bytes

    def preflight(self, profile: GcpNativeRuntimeProfile) -> GcpRuntimePreflight:
        root_uri, bucket_uri = self._artifact_root(profile)
        project = profile.project_id
        self._run_read_only(
            GcpRuntimeBootstrapStep.PROJECT_ACCESS,
            ("gcloud", "projects", "describe", project, "--format=value(projectId)"),
        )
        bucket_res = self._invoke(
            GcpRuntimeBootstrapStep.STORAGE_ACCESS,
            ("gcloud", "storage", "buckets", "describe", bucket_uri, f"--project={project}", "--format=value(name)"),
            GcpRuntimePreflightError,
        )
        if bucket_res.returncode != 0 and not is_gcs_missing(bucket_res):
            raise GcpRuntimePreflightError(
                GcpRuntimeBootstrapStep.STORAGE_ACCESS,
                failed_bytes_command_detail("gcloud access check failed", bucket_res),
            )
        self._run_read_only(
            GcpRuntimeBootstrapStep.TPU_ACCESS,
            (
                "gcloud",
                "compute",
                "tpus",
                "locations",
                "list",
                f"--project={project}",
                "--limit=1",
                "--format=value(locationId)",
            ),
        )
        return GcpRuntimePreflight(
            project,
            bucket_uri,
            f"{root_uri}/control-plane/fleet-state.json",
            (
                GcpRuntimeBootstrapStep.PROJECT_ACCESS,
                GcpRuntimeBootstrapStep.STORAGE_ACCESS,
                GcpRuntimeBootstrapStep.TPU_ACCESS,
            ),
        )

    def ensure_artifact_bucket(
        self, profile: GcpNativeRuntimeProfile, *, location: str = DEFAULT_ARTIFACT_BUCKET_LOCATION
    ) -> str:
        _, bucket_uri = self._artifact_root(profile)
        step = GcpRuntimeBootstrapStep.STORAGE_ENSURE
        err_cls = GcpRuntimeBucketEnsureError
        project = profile.project_id
        desc = ("gcloud", "storage", "buckets", "describe", bucket_uri, f"--project={project}", "--format=value(name)")
        existing = self._invoke(step, desc, err_cls, f"could not inspect artifact bucket {bucket_uri}")
        if existing.returncode == 0:
            return bucket_uri
        if not is_gcs_missing(existing):
            raise err_cls(step, failed_bytes_command_detail(f"could not inspect artifact bucket {bucket_uri}", existing))
        created = self._invoke(
            step,
            (
                "gcloud",
                "storage",
                "buckets",
                "create",
                bucket_uri,
                f"--project={project}",
                f"--location={location}",
                "--uniform-bucket-level-access",
            ),
            err_cls,
            f"could not create artifact bucket {bucket_uri}",
        )
        if (
            created.returncode == 0
            or self._invoke(
                step, desc, err_cls, f"could not confirm artifact bucket {bucket_uri} after create failed"
            ).returncode
            == 0
        ):
            return bucket_uri
        raise err_cls(step, failed_bytes_command_detail(f"could not create artifact bucket {bucket_uri}", created))

    def bootstrap(self, profile: GcpNativeRuntimeProfile, *, use_static_binary: bool = False) -> GcpNativeRuntimeProfile:
        self.preflight(profile)
        self.ensure_artifact_bucket(profile)
        return self.stage_native_worker_binary(profile) if use_static_binary else self.stage_native_worker_wheel(profile)

    def stage_native_worker_binary(
        self, profile: GcpNativeRuntimeProfile, *, expected_sha256: str | None = None
    ) -> GcpNativeRuntimeProfile:
        if self._binary_provider is None:
            raise GcpRuntimeBinaryBuildError(
                GcpRuntimeBootstrapStep.BINARY_BUILD, "no native-worker static binary provider was configured"
            )
        try:
            binary_path = self._binary_provider.locate()
        except (OSError, subprocess.SubprocessError) as exc:
            raise GcpRuntimeBinaryBuildError(
                GcpRuntimeBootstrapStep.BINARY_BUILD, f"native-worker binary provider failed: {exc}"
            ) from exc
        pin = expected_sha256 if expected_sha256 is not None else getattr(self._binary_provider, "expected_sha256", None)
        try:
            dest = stage_binary_to_gcs(
                project_id=profile.project_id,
                artifact_root_uri=profile.artifact_root_uri,
                binary_path=binary_path,
                expected_sha256=pin,
                runner=self._runner,
                command_timeout_s=self.command_timeout_s,
                max_binary_bytes=self.max_binary_bytes,
            )
        except NativeWorkerBinaryError as exc:
            raise GcpRuntimeBinaryBuildError(GcpRuntimeBootstrapStep.BINARY_BUILD, str(exc)) from exc
        except RuntimeError as exc:
            raise GcpRuntimeBinaryStageError(GcpRuntimeBootstrapStep.BINARY_STAGE, str(exc)) from exc
        return replace(profile, native_worker_binary_uri=dest.native_worker_binary_uri)

    @staticmethod
    def binary_destinations_for(
        profile: GcpNativeRuntimeProfile, binary_sha256: str, binary_filename: str
    ) -> GcpRuntimeBinaryDestinations:
        return binary_destinations_for(
            artifact_root_uri=profile.artifact_root_uri, binary_sha256=binary_sha256, binary_filename=binary_filename
        )

    def stage_native_worker_wheel(self, profile: GcpNativeRuntimeProfile) -> GcpNativeRuntimeProfile:
        try:
            wheel_path = self._wheel_builder.build()
        except (OSError, subprocess.SubprocessError) as exc:
            raise GcpRuntimeWheelBuildError(
                GcpRuntimeBootstrapStep.WHEEL_BUILD, f"native-worker wheel builder failed: {exc}"
            ) from exc
        if not isinstance(wheel_path, Path):
            raise GcpRuntimeWheelBuildError(
                GcpRuntimeBootstrapStep.WHEEL_BUILD, "native-worker wheel builder must return pathlib.Path"
            )

        def _val_name(name: str) -> str:
            try:
                return validate_native_worker_wheel_filename(name)
            except GcpNativeRuntimeProfileError as exc:
                raise GcpRuntimeWheelBuildError(
                    GcpRuntimeBootstrapStep.WHEEL_BUILD,
                    f"native-worker wheel {wheel_path} must use a concrete PEP 427 wheel filename",
                ) from exc

        sha = hash_regular_file(
            wheel_path,
            max_bytes=self.max_wheel_bytes,
            label="native-worker wheel",
            validate_name=_val_name,
            make_error=lambda msg: GcpRuntimeWheelBuildError(GcpRuntimeBootstrapStep.WHEEL_BUILD, msg),
        )
        target_uri = self.destinations_for(profile, sha, wheel_path.name).native_worker_wheel_uri
        stage_gcs_object_noclobber(
            runner=self._runner,
            project_id=profile.project_id,
            local_path=wheel_path,
            target_uri=target_uri,
            label="native-worker wheel",
            timeout_s=self.command_timeout_s,
            make_error=lambda msg: GcpRuntimeWheelStageError(GcpRuntimeBootstrapStep.WHEEL_STAGE, msg),
        )
        return replace(profile, native_worker_wheel_uri=target_uri)

    @staticmethod
    def destinations_for(
        profile: GcpNativeRuntimeProfile, wheel_sha256: str, wheel_filename: str
    ) -> GcpRuntimeDestinations:
        if not _WHEEL_SHA256.fullmatch(wheel_sha256):
            raise ValueError("wheel_sha256 must be a lowercase SHA-256 digest")
        try:
            wheel_filename = validate_native_worker_wheel_filename(wheel_filename)
        except GcpNativeRuntimeProfileError as exc:
            raise ValueError("wheel_filename must be a concrete PEP 427 wheel filename") from exc
        root_uri, bucket_uri = GcpRuntimeBootstrap._artifact_root(profile)
        return GcpRuntimeDestinations(
            bucket_uri,
            f"{root_uri}/control-plane/fleet-state.json",
            f"{root_uri}/runtime/wheels/{wheel_sha256}/{wheel_filename}",
        )

    @staticmethod
    def _artifact_root(profile: GcpNativeRuntimeProfile) -> tuple[str, str]:
        parsed = urlsplit(profile.artifact_root_uri)
        if parsed.scheme != "gs" or not parsed.netloc:
            raise ValueError("native GCP runtime profile has an invalid GCS artifact root")
        return profile.artifact_root_uri.rstrip("/"), f"gs://{parsed.netloc}"

    def _run_read_only(self, step: GcpRuntimeBootstrapStep, args: tuple[str, ...]) -> None:
        if (res := self._invoke(step, args, GcpRuntimePreflightError)).returncode != 0:
            raise GcpRuntimePreflightError(step, failed_bytes_command_detail("gcloud access check failed", res))

    def _invoke(
        self,
        step: GcpRuntimeBootstrapStep,
        args: tuple[str, ...],
        error_type: type[GcpRuntimeBootstrapError],
        detail_prefix: str = "gcloud command failed",
    ) -> subprocess.CompletedProcess[bytes]:
        return invoke_bytes_runner(
            self._runner,
            args,
            timeout_s=self.command_timeout_s,
            prefix=detail_prefix,
            make_error=lambda m: error_type(step, m),
        )


__all__ = (
    "DEFAULT_ARTIFACT_BUCKET_LOCATION",
    "GcloudRunner",
    "GcpRuntimeBinaryBuildError",
    "GcpRuntimeBinaryDestinations",
    "GcpRuntimeBinaryStageError",
    "GcpRuntimeBootstrap",
    "GcpRuntimeBootstrapError",
    "GcpRuntimeBootstrapStep",
    "GcpRuntimeBucketEnsureError",
    "GcpRuntimeDestinations",
    "GcpRuntimePreflight",
    "GcpRuntimePreflightError",
    "GcpRuntimeWheelBuildError",
    "GcpRuntimeWheelStageError",
    "NativeWorkerBinaryProvider",
    "NativeWorkerWheelBuilder",
)
