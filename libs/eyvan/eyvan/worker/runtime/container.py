# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable OCI container workload execution for Eyvan native workers."""

from __future__ import annotations

import json
import os
import re
import shlex
import time
import typing as tp
from dataclasses import dataclass
from pathlib import Path

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus, MutationContext
from eyvan.records import NativeContainerConfig, native_container_mount_targets_overlap
from eyvan.secrets import redact_secret_material
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime._multihost_site import CROSS_REGION_TRANSFER_BANNED_EXIT_CODE
from eyvan.worker.runtime.oci_callable_stager import (
    OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY,
    OCI_CALLABLE_RUNNER_FILENAME,
    OCI_DEPENDENCY_ENTRY_FILENAME,
    OCI_WORKSPACE_ENTRY_FILENAME,
    stage_oci_callable_runner,
)
from eyvan.worker.runtime.systemd_transient import (
    _OUTPUT_SUPPRESSED,
    SystemdCommandRunner,
    SystemdTransientServiceExecutor,
    _environment,
    _escape_systemd_exec_arg,
    _record_secret_bearing,
    _write_environment_file,
)

_CONTAINER_ID = re.compile(r"[0-9a-f]{12,64}\Z")
_STAGED_MODULES = {
    "eyvan.worker.runtime.callable_worker": OCI_CALLABLE_RUNNER_FILENAME,
    "eyvan.worker.runtime.dependency_entry": OCI_DEPENDENCY_ENTRY_FILENAME,
    "eyvan.worker.runtime.workspace_entry": OCI_WORKSPACE_ENTRY_FILENAME,
}
_ACTIVE_CONTAINER_STATES = frozenset(("created", "paused", "restarting", "running", "removing"))
_CONTAINER_STOP_SETTLE_S, _CONTAINER_STOP_SETTLE_POLL_S = 30.0, 0.5
_HOST_ONLY_BASE_ENVIRONMENT = frozenset("LOGNAME PATH PYTHONHOME SHELL USER VIRTUAL_ENV".split())
_OCI_CALLABLE_RUNNER_DIR = "oci-callable-runner"
_DOCKER_PULL_POLICIES = {"always": "always", "if-not-present": "missing", "never": "never"}
_SYSTEMD_CONTAINER_PROPS = (
    "--property=RemainAfterExit=yes",
    "--property=KillMode=control-group",
    "--property=StandardOutput=journal",
    "--property=StandardError=journal",
    "--property=LimitMEMLOCK=infinity",
    "--property=LimitNOFILE=100000",
    "--setenv=HOME=/root",
    "--setenv=PATH=/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
)
_Outcome: tp.TypeAlias = tp.Literal["present", "missing", "unavailable"]


def _env_seconds(name: str, default: float) -> float:
    return _rc.env_float(name, default, non_negative=True)


@dataclass(frozen=True, slots=True)
class _ContainerMount:
    source: str
    target: str
    read_only: bool


@dataclass(frozen=True, slots=True)
class _ContainerState:
    name: str
    error: str
    exit_code: int | None


def _container_state(payload: tp.Mapping[str, JsonValue]) -> tuple[_ContainerState | None, str]:
    if "State" not in payload:
        return None, "Docker inspection has no container State object"
    if not isinstance(raw := payload["State"], dict):
        return None, "Docker inspection has a non-object container State"
    if "Status" not in raw:
        return None, "Docker inspection State has no Status"
    name, err, code = raw["Status"], raw.get("Error", ""), raw.get("ExitCode")
    if not isinstance(name, str) or not name.strip():
        return None, "Docker inspection State has a non-string Status"
    if not isinstance(err, str):
        return None, "Docker inspection State has a non-string Error"
    if code is not None and (isinstance(code, bool) or not isinstance(code, int)):
        return None, "Docker inspection State has a non-integer ExitCode"
    return _ContainerState(name.strip().lower(), "Docker reported a container error" if err.strip() else "", code), ""


def docker_container_name(remote_id: str) -> str:
    return _rc.safe_prefixed_name(remote_id, prefix="eyvan-container", label="container")


def _absolute_path(value: str, label: str) -> str:
    if not value or "\x00" in value:
        raise ValueError(f"native OCI {label} must be a non-empty NUL-free absolute path")
    if not value.startswith("/") or value.startswith("//"):
        raise ValueError(f"native OCI {label} must be an absolute path")
    if any(part in {".", ".."} for part in value.split("/")):
        raise ValueError(f"native OCI {label} must not contain dot path segments")
    if value == "/":
        raise ValueError(f"native OCI {label} must not be root")
    return value.rstrip("/")


class DockerContainerExecutor(SystemdTransientServiceExecutor):
    """Run native workloads in OCI images through the local Docker daemon."""

    def __init__(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        container: NativeContainerConfig,
        artifact_mounts: tp.Sequence[str] = (),
        workload_directory: str | os.PathLike[str] = _rc.DEFAULT_WORKLOAD_DIRECTORY,
        multihost_directory: str | os.PathLike[str] = _rc.MULTIHOST_SITE_PATH,
        base_environment: tp.Mapping[str, str] | None = None,
        command_runner: SystemdCommandRunner | None = None,
        boot_id_reader: tp.Callable[[], str | None] | None = None,
        cgroup_processes_reader: tp.Callable[[str], bool | None] | None = None,
        use_exit_type_cgroup: bool = False,
        command_timeout_s: float = 315.0,
        docker_stop_timeout_s: int = 30,
        verify_docker: bool = True,
    ) -> None:
        self._container_workload_directory = _absolute_path(str(workload_directory), "workload_directory")
        self._container_multihost_directory = _absolute_path(str(multihost_directory), "multihost_directory")
        if not container.image.strip() or "\x00" in container.image:
            raise ValueError("native OCI image must be a non-empty NUL-free string")
        if container.pull_policy not in _DOCKER_PULL_POLICIES:
            raise ValueError("native OCI pull_policy must be always, if-not-present, or never")
        self._image, self._pull_policy, self._privileged = (
            container.image.strip(),
            container.pull_policy,
            container.privileged,
        )
        self._working_dir = _absolute_path(
            self._container_workload_directory if container.working_dir is None else container.working_dir, "working_dir"
        )
        cfg_mounts: list[_ContainerMount] = []
        for m in container.mounts:
            src, dst = _absolute_path(m.source, "mount source"), _absolute_path(m.target, "mount target")
            if "," in src or "," in dst:
                raise ValueError("native OCI mount paths must not contain commas")
            cfg_mounts.append(_ContainerMount(src, dst, m.read_only))
        if len(cfg_mounts) != len({m.target for m in cfg_mounts}):
            raise ValueError("native OCI mounts must not contain duplicate targets")
        self._artifact_mounts = tuple(_absolute_path(dst, "artifact destination") for dst in artifact_mounts)
        if len(self._artifact_mounts) != len(set(self._artifact_mounts)):
            raise ValueError("native OCI artifact mounts must not contain duplicate destinations")
        if (
            isinstance(docker_stop_timeout_s, bool)
            or not isinstance(docker_stop_timeout_s, int)
            or docker_stop_timeout_s < 0
        ):
            raise ValueError("native OCI docker stop timeout must be a non-negative integer")
        if not isinstance(verify_docker, bool):
            raise ValueError("native OCI Docker verification setting must be a boolean")
        self._docker_stop_timeout_s = docker_stop_timeout_s
        super().__init__(
            state_dir,
            command_runner=command_runner,
            boot_id_reader=boot_id_reader,
            cgroup_processes_reader=cgroup_processes_reader,
            use_exit_type_cgroup=use_exit_type_cgroup,
            base_environment=base_environment,
            command_timeout_s=command_timeout_s,
            _defer_startup_recovery=True,
        )
        self.containers_dir = self.state_dir / "containers"
        _rc.ensure_owned_directory(self.containers_dir)
        self._recover_startup()
        self._oci_callable_runner_directory = self.state_dir / _OCI_CALLABLE_RUNNER_DIR
        self._oci_callable_runner = stage_oci_callable_runner(self._oci_callable_runner_directory)
        mounts = (
            _ContainerMount(self._container_workload_directory, self._container_workload_directory, False),
            _ContainerMount(self._container_multihost_directory, self._container_multihost_directory, True),
            _ContainerMount(str(self._oci_callable_runner_directory), OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY, True),
            *(_ContainerMount(dst, dst, True) for dst in self._artifact_mounts),
            *cfg_mounts,
        )
        for i, m in enumerate(mounts):
            if "," in m.source or "," in m.target:
                raise ValueError("native OCI mount paths must not contain commas")
            if any(native_container_mount_targets_overlap(m.target, prev.target) for prev in mounts[:i]):
                raise ValueError("native OCI automatic and configured mounts must not overlap")
        self._automatic_mounts = mounts
        if verify_docker:
            r = self._run(("docker", "version", "--format", "{{.Server.Version}}"))
            if r.returncode != 0:
                raise RuntimeError("native OCI runtime requires a working Docker daemon")
            if not r.stdout.strip():
                raise RuntimeError("native OCI runtime could not determine the Docker server version")

    def _container_entrypoint(self, entrypoint: str) -> str:
        if (parts := _rc.split_safe_shell_command(entrypoint)) is None or not any(p in _STAGED_MODULES for p in parts):
            return entrypoint
        rewritten, changed = [], False
        for i, p in enumerate(parts):
            if p in _STAGED_MODULES and i >= 2 and parts[i - 1] == "-m" and rewritten[-1:] == ["-m"]:
                rewritten[-1], changed = f"{OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY}/{_STAGED_MODULES[p]}", True
            else:
                rewritten.append(p)
        return shlex.join(rewritten) if changed else entrypoint

    def _container_env_file_path(self, remote_id: str) -> Path:
        return self.containers_dir / f"{_rc.record_name(remote_id)}.env"

    def _environment_file_paths(self, remote_id: str) -> tuple[Path, ...]:
        return (*super()._environment_file_paths(remote_id), self._container_env_file_path(remote_id))

    def _setup_file_paths(self, remote_id: str) -> tuple[Path, Path, int, int]:
        fn = f"{_rc.record_name(remote_id)}.json"
        return (
            self.state_dir / _OCI_CALLABLE_RUNNER_DIR / "setup" / fn,
            Path(OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY) / "setup" / fn,
            0o755,
            0o644,
        )

    def _setup_file_host_paths(self, remote_id: str) -> tuple[Path, ...]:
        return (
            *super()._setup_file_host_paths(remote_id),
            self.state_dir / _OCI_CALLABLE_RUNNER_DIR / "setup" / f"{_rc.record_name(remote_id)}.json",
        )

    def _environment_temporary_directories(self) -> tuple[Path, ...]:
        return (*super()._environment_temporary_directories(), self.containers_dir)

    def _record_fields(
        self, spec: tp.Mapping[str, JsonValue], remote_id: str, environment: tp.Mapping[str, str]
    ) -> tp.Mapping[str, JsonValue]:
        return {
            "container_name": docker_container_name(remote_id),
            "container_image": self._image,
            "container_cidfile": str(self.containers_dir / f"{_rc.record_name(remote_id)}.cid"),
        }

    def _validate_accelerators(self, spec: tp.Mapping[str, JsonValue]) -> tuple[bool, bool]:
        if not isinstance(gang := spec.get("gang"), dict):
            raise ValueError("native OCI workloads require a gang resource contract")
        if not isinstance(per_replica := gang.get("per_replica"), dict):
            raise ValueError("native OCI gang per_replica resources must be a mapping")
        flags: list[bool] = []
        for name in ("gpu", "tpu"):
            raw = per_replica.get(name, 0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"native OCI gang {name} resources must be numeric")
            if raw < 0:
                raise ValueError(f"native OCI gang {name} resources must not be negative")
            flags.append(raw > 0)
        gpu, tpu = flags
        if tpu and not self._privileged:
            raise ValueError("native OCI TPU workloads require runtime.container.privileged=true")
        if gpu and tpu:
            raise ValueError("native OCI workloads cannot request GPU and TPU resources together")
        return gpu, tpu

    def _container_record_reference(self, record: tp.Mapping[str, JsonValue]) -> tuple[str, ...]:
        refs: list[str] = []
        if name := _rc.nonempty_str(record, "container_name"):
            refs.append(name)
        if (cid := _rc.nonempty_str(record, "container_id")) and _CONTAINER_ID.fullmatch(cid) and cid not in refs:
            refs.append(cid)
        if cidfile := _rc.nonempty_str(record, "container_cidfile"):
            try:
                val = Path(cidfile).read_text(encoding="utf-8").strip()
            except OSError:
                val = ""
            if _CONTAINER_ID.fullmatch(val) and val not in refs:
                refs.append(val)
        return tuple(refs)

    def _require_ref(self, record: tp.Mapping[str, JsonValue]) -> str:
        if not (refs := self._container_record_reference(record)):
            raise RuntimeError("native OCI execution record has no container reference")
        return refs[0]

    def _observed_container(self, record: JsonObject) -> tuple[_Outcome, JsonObject | None, str]:
        for ref in self._container_record_reference(record):
            r = self._run(("docker", "container", "inspect", "--format", "{{json .}}", ref))
            if r.returncode == 0:
                try:
                    payload = json.loads(r.stdout.strip())
                except json.JSONDecodeError as exc:
                    return "unavailable", None, f"Docker returned invalid container inspection JSON: {exc}"
                if not is_json_object(payload):
                    return "unavailable", None, "Docker returned a non-object container inspection"
                if isinstance(cid := payload.get("Id"), str) and _CONTAINER_ID.fullmatch(cid):
                    record["container_id"] = cid
                return "present", payload, ""
            raw = (r.stderr.strip() or r.stdout.strip()).lower()
            if "no such container" not in raw and "no such object" not in raw:
                return "unavailable", None, "Docker container inspect failed"
        return "missing", None, "Docker container is absent"

    def _container_environment(self, environment: tp.Mapping[str, str]) -> dict[str, str]:
        launch_env = {
            **{k: v for k, v in self._base_environment.items() if k not in _HOST_ONLY_BASE_ENVIRONMENT},
            **environment,
        }
        _rc.with_cross_region_pythonpath(launch_env, OCI_CALLABLE_RUNNER_CONTAINER_DIRECTORY)
        launch_env["HOME"], launch_env["EYVAN_CONTAINER_RUNTIME"] = self._container_workload_directory, "1"
        return launch_env

    def _prepare_launch(self, record: tp.Mapping[str, JsonValue], spec: tp.Mapping[str, JsonValue]) -> None:
        outcome, _, detail = self._observed_container(dict(record))
        if outcome == "present":
            raise RuntimeError("a container with this durable Eyvan name already exists")
        if outcome == "unavailable":
            raise RuntimeError(f"cannot inspect native OCI container before launch: {detail}")
        cidfile = _rc.require_record_field(
            record, "container_cidfile", "native OCI execution record has no container cidfile"
        )
        try:
            _rc.durable_unlink(Path(cidfile))
        except OSError:
            raise RuntimeError("could not clear stale native OCI cidfile") from None
        remote_id = _rc.require_record_field(record, "remote_id", "native OCI execution record has no remote ID")
        launch_env = self._container_environment(_environment(spec))
        _write_environment_file(self._container_env_file_path(remote_id), self._resolved_launch_environment(launch_env))
        self._stage_setup_file(remote_id, spec)

    def _launch_command(
        self,
        unit_name: str,
        entrypoint: str,
        environment: tp.Mapping[str, str],
        *,
        record: tp.Mapping[str, JsonValue],
        spec: tp.Mapping[str, JsonValue],
    ) -> tuple[str, ...]:
        del environment
        container_name = _rc.require_record_field(
            record, "container_name", "native OCI execution record has no container name"
        )
        cidfile = _rc.require_record_field(
            record, "container_cidfile", "native OCI execution record has no container cidfile"
        )
        remote_id = _rc.require_record_field(record, "remote_id", "native OCI execution record has no remote ID")
        entrypoint = self._container_entrypoint(self._rewrite_staged_setup_entrypoint(entrypoint, remote_id))
        gpu_requested, _ = self._validate_accelerators(spec)
        mount_args = tuple(
            opt
            for m in self._automatic_mounts
            for opt in ("--mount", f"type=bind,src={m.source},dst={m.target}{',readonly' if m.read_only else ''}")
        )
        return (
            *self._systemd_run_prefix(unit_name),
            *_SYSTEMD_CONTAINER_PROPS,
            "docker",
            "run",
            "--pull",
            _DOCKER_PULL_POLICIES[self._pull_policy],
            "--rm",
            "--name",
            container_name,
            "--cidfile",
            cidfile,
            "--network",
            "host",
            "--workdir",
            self._working_dir,
            "--label",
            "eyvan.managed=true",
            "--label",
            f"eyvan.remote-id={remote_id}",
            "--label",
            "eyvan.worker.runtime=native-container",
            *mount_args,
            "--env-file",
            str(self._container_env_file_path(remote_id)),
            *(("--gpus", "all") if gpu_requested else ()),
            *(("--privileged",) if self._privileged else ()),
            "--entrypoint",
            "/bin/sh",
            self._image,
            "-c",
            _escape_systemd_exec_arg(entrypoint),
        )

    def submit(self, spec: tp.Mapping[str, JsonValue], context: MutationContext) -> str:
        self._validate_accelerators(spec)
        return super().submit(spec, context)

    def _inspect_state(self, record: JsonObject) -> tuple[_Outcome, _ContainerState | None, JsonObject | None, str]:
        outcome, payload, detail = self._observed_container(record)
        if outcome != "present" or payload is None:
            return outcome, None, None, detail
        state, state_error = _container_state(payload)
        return outcome, state, payload, state_error or detail

    def process_status(self, remote_id: str) -> JsonObject:
        if (record := self._read_locked_record(remote_id)) is None:
            return {"remote_id": remote_id, "observed": False, "detail": "no durable execution record"}
        base: JsonObject = {"remote_id": remote_id, "runtime": "native-container", "observed": False}
        if _record_secret_bearing(record):
            return {**base, "detail": _OUTPUT_SUPPRESSED, "output_suppressed": True}
        outcome, state, payload, detail = self._inspect_state(record)
        if outcome != "present" or state is None or payload is None:
            return {**base, "detail": detail or f"native OCI container is {outcome}"}
        raw_state = payload.get("State")
        return {
            **base,
            "observed": True,
            "container_name": record.get("container_name"),
            "state": state.name,
            "exit_code": state.exit_code,
            "main_pid": _rc.positive_int(raw_state.get("Pid")) if isinstance(raw_state, dict) else None,
            "pids": None,
            "process_count": None,
            "detail": state.error or detail,
        }

    def _runtime_status(self, record: JsonObject) -> tuple[ExecutionWorkloadStatus, str] | None:
        outcome, state, _, detail = self._inspect_state(record)
        if outcome == "missing":
            return None
        if outcome != "present":
            return ExecutionWorkloadStatus.INDETERMINATE, f"cannot observe native OCI container: {detail}"
        if state is None:
            return ExecutionWorkloadStatus.INDETERMINATE, detail
        stop_requested = self._record_boolean(record, "stop_requested")
        reclaim_notified = record.get("reclaim_notified") is True
        if state.name in {"created", "restarting"}:
            return ExecutionWorkloadStatus.PENDING, f"native OCI container is {state.name}"
        if state.name in {"running", "paused"}:
            return ExecutionWorkloadStatus.RUNNING, f"native OCI container is {state.name}"
        if state.name == "removing":
            return ExecutionWorkloadStatus.INDETERMINATE, "native OCI container is being removed"
        if state.name in {"exited", "dead"}:
            if state.name == "exited" and state.exit_code is None:
                return ExecutionWorkloadStatus.INDETERMINATE, "Docker inspection State has no integer ExitCode"
            if stop_requested:
                return ExecutionWorkloadStatus.STOPPED, "native OCI container stopped by Eyvan"
            if state.name == "exited" and state.exit_code == CROSS_REGION_TRANSFER_BANNED_EXIT_CODE:
                return self._cross_region_banned(record)
            if reclaim_notified:
                return ExecutionWorkloadStatus.STOPPED, "native OCI container exited after graceful reclaim notice"
            if state.name == "exited" and state.exit_code == 0:
                return ExecutionWorkloadStatus.SUCCEEDED, "native OCI container completed successfully"
            suffix = f": {state.error}" if state.error else ""
            if state.name == "dead":
                return ExecutionWorkloadStatus.FAILED, f"native OCI container is dead{suffix}"
            return ExecutionWorkloadStatus.FAILED, f"native OCI container exited with status {state.exit_code!r}{suffix}"
        return (
            ExecutionWorkloadStatus.INDETERMINATE,
            f"Docker reported unexpected native OCI container state {state.name}",
        )

    def _force_remove_container(self, mutable: JsonObject, reference: str, *, created_only: bool = False) -> None:
        r = self._run(("docker", "rm", "--force", reference))
        if self._observed_container(mutable)[0] == "missing":
            return
        if r.returncode != 0:
            raise RuntimeError("Docker could not remove the native OCI container")
        label = "created native OCI container" if created_only else "native OCI container"
        raise RuntimeError(f"Docker remove returned successfully but the {label} still exists")

    def _stop_runtime(self, record: tp.Mapping[str, JsonValue]) -> None:
        mutable: JsonObject = dict(record)
        outcome, state, _, detail = self._inspect_state(mutable)
        if outcome == "missing":
            return
        if outcome != "present":
            raise RuntimeError(f"cannot inspect native OCI container before stop: {detail}")
        if state is None:
            raise RuntimeError(detail)
        if state.name not in _ACTIVE_CONTAINER_STATES:
            return
        ref = self._require_ref(mutable)
        if state.name == "created":
            self._force_remove_container(mutable, ref, created_only=True)
            return
        r = self._run(("docker", "stop", "--time", str(self._docker_stop_timeout_s), ref))
        deadline = time.monotonic() + _env_seconds("EYVAN_CONTAINER_STOP_SETTLE_S", _CONTAINER_STOP_SETTLE_S)
        poll_s = _env_seconds("EYVAN_CONTAINER_STOP_POLL_S", _CONTAINER_STOP_SETTLE_POLL_S)
        while True:
            o, st, _, _ = self._inspect_state(mutable)
            if o == "missing" or (o == "present" and st is not None and st.name not in _ACTIVE_CONTAINER_STATES):
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)
        if r.returncode != 0:
            raise RuntimeError("Docker could not stop the native OCI container")
        raise RuntimeError("Docker stop returned successfully but the native OCI container is still active")

    def _remove_remaining_container(self, record: tp.Mapping[str, JsonValue]) -> None:
        mutable: JsonObject = dict(record)
        outcome, _, detail = self._observed_container(mutable)
        if outcome == "missing":
            return
        if outcome != "present":
            raise RuntimeError(f"cannot inspect native OCI container before removal: {detail}")
        self._force_remove_container(mutable, self._require_ref(mutable))

    _after_systemd_stop = _remove_remaining_container
    _retire_terminal_runtime = _remove_remaining_container

    def _runtime_logs(self, record: tp.Mapping[str, JsonValue]) -> str | None:
        mutable: JsonObject = dict(record)
        if self._observed_container(mutable)[0] != "present" or not (refs := self._container_record_reference(mutable)):
            return None
        r = self._run(("docker", "logs", refs[0]))
        return redact_secret_material(r.stdout) if r.returncode == 0 else None


__all__ = ("DockerContainerExecutor", "docker_container_name")
