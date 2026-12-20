# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Authenticated HTTP transport for one Eyvan native execution worker."""

from __future__ import annotations

import argparse
import json
import logging
import os
import typing as tp
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.observability import trace_span
from eyvan._internal.trace_context import remote_trace_parent
from eyvan.capacity.drivers.base import ExecutionDriver, ExecutionWorkloadReport, StaleMutationError
from eyvan.records import NativeContainerConfig, NativeRuntimeConfig
from eyvan.worker.agent import models as _m
from eyvan.worker.device_metrics import DeviceSample, TpuSnapshot
from eyvan.worker.device_probe import HostDeviceProbe, NativeDeviceProbeRequest
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime.local_process import LocalProcessExecutor
from eyvan.worker.runtime.registry import ExecCapableExecutionDriver, IntrospectableExecutionDriver
from eyvan.worker.runtime.stage_executor import AssetStageDriver, LocalAssetStageExecutor
from eyvan.worker.runtime.systemd_transient import SystemdLogsUnavailableError, SystemdTransientServiceExecutor

logger = logging.getLogger(__name__)
_context = _rc.mutation_context
_DEFAULT_PATH = "/opt/eyvan-native/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def _read_json_file(path: Path, label: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read native worker {label} file: {exc}") from exc


def _runtime_environment(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, tp.Mapping):
        raise ValueError("native worker runtime environment must be a mapping")
    try:
        return NativeRuntimeConfig(env=dict(value)).env
    except Exception as exc:
        raise ValueError(f"native worker runtime environment is invalid: {exc}") from exc


def create_native_worker_app(
    executor: ExecutionDriver | None = None,
    *,
    state_dir: str | os.PathLike[str] | None = None,
    secret: str | None = None,
    correlation_enabled: bool = False,
    systemd_transient: bool = False,
    systemd_exit_type_cgroup: bool = False,
    runtime_env: tp.Mapping[str, str] | None = None,
    runtime_container: NativeContainerConfig | None = None,
    container_artifact_mounts: tp.Sequence[str] = (),
    stager: AssetStageDriver | None = None,
    tpu_snapshots: tp.Callable[[], tp.Sequence[TpuSnapshot]] | None = None,
) -> FastAPI:
    """Create one authenticated native execution-worker FastAPI application."""
    if executor is not None and (
        state_dir is not None
        or systemd_transient
        or runtime_env is not None
        or runtime_container is not None
        or container_artifact_mounts
    ):
        raise ValueError("default native worker options cannot be combined with an explicit executor")
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("native worker requires a non-empty bearer secret")
    if not isinstance(correlation_enabled, bool):
        raise ValueError("native worker correlation setting must be a boolean")
    if not isinstance(systemd_exit_type_cgroup, bool):
        raise ValueError("systemd ExitType cgroup setting must be a boolean")
    env_map = _runtime_environment(runtime_env)
    mounts = _rc.validate_container_artifact_mounts(list(container_artifact_mounts))
    if runtime_container is not None and not isinstance(runtime_container, NativeContainerConfig):
        raise ValueError("native worker container runtime must be a NativeContainerConfig")
    if env_map and not systemd_transient:
        raise ValueError("native worker runtime environment requires systemd_transient")
    if runtime_container is not None and not systemd_transient:
        raise ValueError("native worker container runtime requires systemd_transient")
    if runtime_container is None and mounts:
        raise ValueError("native worker container artifact mounts require a container runtime")

    wdir = os.getenv("EYVAN_NATIVE_WORKLOAD_DIRECTORY", _rc.DEFAULT_WORKLOAD_DIRECTORY)
    if executor is None:
        if not systemd_transient:
            executor = LocalProcessExecutor(state_dir=state_dir)
        else:
            wuser = os.getenv("EYVAN_NATIVE_WORKLOAD_USER", "eyvan-workload")
            base_env = {
                "TPU_LOG_DIR": os.getenv("TPU_LOG_DIR", f"{wdir}/tpu_logs"),
                **env_map,
                "HOME": wdir,
                "LOGNAME": wuser,
                "PATH": os.getenv("PATH", _DEFAULT_PATH),
                "USER": wuser,
                "VIRTUAL_ENV": os.getenv("VIRTUAL_ENV", "/opt/eyvan-native/venv"),
                "XDG_CACHE_HOME": os.getenv("XDG_CACHE_HOME", f"{wdir}/.cache"),
            }
            if runtime_container is not None:
                from eyvan.worker.runtime.container import DockerContainerExecutor

                executor = DockerContainerExecutor(
                    state_dir=state_dir,
                    container=runtime_container,
                    artifact_mounts=mounts,
                    use_exit_type_cgroup=systemd_exit_type_cgroup,
                    workload_directory=wdir,
                    base_environment=base_env,
                )
            else:
                executor = SystemdTransientServiceExecutor(
                    state_dir=state_dir,
                    use_exit_type_cgroup=systemd_exit_type_cgroup,
                    workload_user=wuser,
                    workload_group=os.getenv("EYVAN_NATIVE_WORKLOAD_GROUP", "eyvan-workload"),
                    workload_directory=wdir,
                    base_environment=base_env,
                )
    if stager is None:
        cand = LocalAssetStageExecutor.from_environment(Path(wdir) / "stages")
        stager = cand if cand.allowed_prefixes else None

    app = FastAPI(title="Eyvan Native Worker", version="1.0.0", docs_url=None, redoc_url=None)
    app.state.executor = executor
    app.state.stager = stager
    probe = HostDeviceProbe(tpu_snapshots)

    def authenticate_credentials(authorization: str | None = Header(default=None)) -> None:
        _rc.verify_bearer_credential(authorization, secret, detail="invalid native worker credential")

    async def authenticate(request: Request, _auth: None = Depends(authenticate_credentials)) -> tp.AsyncIterator[None]:
        if not correlation_enabled:
            yield
            return
        span_attrs = {"http.request.method": request.method, "http.route": request.scope["route"].path}
        with (
            remote_trace_parent(request.headers.get("traceparent"), enabled=True),
            trace_span("eyvan.native_worker_request", **span_attrs),
        ):
            yield

    auth = [Depends(authenticate)]
    for exc_type, status_code, code in (
        (StaleMutationError, 409, _m.MutationConflictCode.STALE_MUTATION.value),
        (SystemdLogsUnavailableError, 503, "logs_unavailable"),
        (ValueError, 400, "invalid_configuration"),
    ):
        app.add_exception_handler(exc_type, _rc.json_error_handler(status_code, code))

    health_resp = _m.NativeWorkerHealth(status="ok", runtime="native-worker")
    w = "/api/v1/workloads/{remote_id}"
    app.add_api_route("/healthz", lambda: health_resp, methods=["GET"])
    app.add_api_route("/api/v1/health", lambda: health_resp, methods=["GET"], dependencies=auth)
    app.add_api_route("/api/v1/build", _rc.agent_build_from_identity, methods=["GET"], dependencies=auth)
    app.add_api_route(w, lambda remote_id: executor.status(remote_id), methods=["GET"], dependencies=auth)
    app.add_api_route(
        f"{w}/logs",
        lambda remote_id: executor.logs(remote_id),
        methods=["GET"],
        dependencies=auth,
        response_class=PlainTextResponse,
    )

    @app.post("/api/v1/cells/{cell_id}/stage-actions", dependencies=auth)
    def stage_asset(cell_id: str, body: _m.NativeStageActionRequest) -> _m.CellStageActionResult:
        if stager is None:
            raise HTTPException(
                status_code=501,
                detail="this native worker declares no managed staging sources; "
                "set EYVAN_CELL_STAGE_SOURCES on the worker host to the prefixes this fleet may fetch",
            )
        res = _rc.dispatch_stage_action(stager, cell_id, body.action, body.asset, max_bytes=body.max_bytes)
        return _rc.stage_result_to_wire(body.asset, body.action, res)

    @app.post("/api/v1/workloads", dependencies=auth)
    def submit(body: _m.WorkloadRequest) -> _m.WorkloadReference:
        wid = meta.get("eyvan_workload_id") if isinstance(meta := body.spec.get("metadata"), dict) else None
        if not isinstance(wid, str) or not wid.strip():
            raise HTTPException(status_code=422, detail="native worker workload metadata requires eyvan_workload_id")
        return _m.WorkloadReference(remote_id=executor.submit(body.spec, _context(body)))

    def _mutate(action: str, remote_id: str, body: _m.WorkloadMutationRequest) -> ExecutionWorkloadReport:
        getattr(executor, action)(remote_id, _context(body))
        return executor.status(remote_id)

    @app.post(f"{w}/device-metrics", dependencies=auth)
    def device_metrics(remote_id: str, body: NativeDeviceProbeRequest) -> list[DeviceSample]:
        return probe.collect(executor, remote_id, body, fencing_token=body.fencing_token)

    @app.post(f"{w}/stop", dependencies=auth)
    def stop(remote_id: str, body: _m.WorkloadMutationRequest) -> ExecutionWorkloadReport:
        return _mutate("stop", remote_id, body)

    @app.post(f"{w}/retire", dependencies=auth)
    def retire(remote_id: str, body: _m.WorkloadMutationRequest) -> ExecutionWorkloadReport:
        return _mutate("retire", remote_id, body)

    @app.post(f"{w}/checkpoint", dependencies=auth)
    def checkpoint(remote_id: str, body: _m.CheckpointRequest) -> _m.WorkloadReference:
        rid = executor.checkpoint(remote_id, hook=body.hook, output_uri=body.output_uri, context=_context(body))
        return _m.WorkloadReference(remote_id=rid)

    @app.post(f"{w}/reclaim-notice", dependencies=auth)
    def reclaim_notice(remote_id: str, body: _m.ReclaimNoticeRequest) -> ExecutionWorkloadReport:
        if not callable(notifier := getattr(executor, "notify_reclaim", None)):
            msg = f"execution backend {type(executor).__name__} does not support graceful reclaim notices"
            raise HTTPException(status_code=501, detail=msg)
        notifier(remote_id, notice=_rc.reclaim_notice_payload(body), grace_s=body.grace_seconds, context=_context(body))
        return executor.status(remote_id)

    @app.get(f"{w}/checkpoint-uri", dependencies=auth, response_model=None)
    def checkpoint_uri(remote_id: str) -> JsonObject:
        reader = getattr(executor, "read_checkpoint_uri", None)
        uri = reader(remote_id) if callable(reader) else None
        return {"remote_id": remote_id, "checkpoint_uri": uri.strip() if isinstance(uri, str) and uri.strip() else None}

    @app.get(f"{w}/log-page", dependencies=auth, response_model=None)
    def log_page(remote_id: str, after: str = "", limit: int = 200) -> JsonObject:
        if (page_fn := getattr(executor, "log_page", None)) is None:
            msg = f"execution backend {type(executor).__name__} does not expose structured logs"
            raise HTTPException(status_code=501, detail=msg)
        return _rc.log_page_to_wire(page_fn(remote_id, after=after, limit=limit))

    @app.get(f"{w}/process-status", dependencies=auth, response_model=None)
    def process_status(remote_id: str) -> JsonObject:
        if not isinstance(executor, IntrospectableExecutionDriver):
            raise HTTPException(
                status_code=501, detail="this native execution backend does not expose process introspection"
            )
        return executor.process_status(remote_id)

    @app.post(f"{w}/exec", dependencies=auth, response_model=None)
    def exec_in_workload(remote_id: str, body: _m.ExecRequest) -> JsonObject:
        if not isinstance(executor, ExecCapableExecutionDriver):
            raise HTTPException(status_code=501, detail="this native execution backend cannot exec beside a workload")
        return executor.exec_in_workload(remote_id, list(body.command), timeout_s=body.timeout_s)

    return app


def main(argv: tp.Sequence[str] | None = None) -> int:
    """Run a native worker HTTP server."""
    parser = argparse.ArgumentParser(description="Run an Eyvan native execution worker")
    for flag, kw in (
        ("--host", {"default": os.getenv("EYVAN_NATIVE_WORKER_HOST", "0.0.0.0")}),
        ("--port", {"type": int, "default": int(os.getenv("EYVAN_NATIVE_WORKER_PORT", "8100"))}),
        ("--state-dir", {"default": os.getenv("EYVAN_NATIVE_WORKER_STATE_DIR")}),
        ("--secret", {"default": os.getenv("EYVAN_NATIVE_WORKER_SECRET")}),
        ("--secret-file", {"type": Path}),
        ("--runtime-env-file", {"type": Path}),
        ("--container-runtime-file", {"type": Path}),
        ("--mtls-mode", {"default": os.getenv("EYVAN_MUTUAL_TLS_MODE", "off")}),
        ("--mtls-trust-bundle", {"default": os.getenv("EYVAN_MUTUAL_TLS_TRUST_BUNDLE", "")}),
        ("--mtls-certificate", {"default": os.getenv("EYVAN_MUTUAL_TLS_CERTIFICATE", "")}),
        ("--mtls-private-key", {"default": os.getenv("EYVAN_MUTUAL_TLS_PRIVATE_KEY", "")}),
        ("--systemd-transient", {"action": "store_true"}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not 0 < args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.secret is not None and args.secret_file is not None:
        parser.error("set only one of --secret or --secret-file")

    from eyvan.identity.mtls import MutualTlsFiles, parse_mutual_tls_mode, server_ssl_context, server_ssl_options

    try:
        mode = parse_mutual_tls_mode(args.mtls_mode)
        files = MutualTlsFiles(args.mtls_trust_bundle, args.mtls_certificate, args.mtls_private_key)
        server_ssl_context(mode, files)
        ssl_options = server_ssl_options(mode, files)
        exit_type_cgroup = _rc.env_bool("EYVAN_SYSTEMD_EXIT_TYPE_CGROUP", default=False)
        correlation = _rc.env_bool("EYVAN_CORRELATION_ENABLED", default=False)
        runtime_env = (
            _runtime_environment(_read_json_file(args.runtime_env_file, "runtime environment"))
            if args.runtime_env_file is not None
            else None
        )
        runtime_container: NativeContainerConfig | None = None
        artifact_mounts: tuple[str, ...] = ()
        if args.container_runtime_file is not None:
            raw = _read_json_file(args.container_runtime_file, "container runtime")
            if not is_json_object(raw) or set(raw) != {"artifact_mounts", "container"}:
                raise ValueError("native worker container runtime file must contain container and artifact_mounts")
            try:
                runtime_container = NativeContainerConfig.model_validate(raw["container"])
            except Exception as exc:
                raise ValueError(f"native worker container runtime is invalid: {exc}") from exc
            artifact_mounts = _rc.validate_container_artifact_mounts(raw["artifact_mounts"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    secret = args.secret
    os.environ.pop("EYVAN_NATIVE_WORKER_SECRET", None)
    if args.secret_file is not None:
        try:
            secret = args.secret_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            parser.error(f"could not read --secret-file: {exc}")
        try:
            args.secret_file.unlink()
        except OSError as exc:
            logger.warning("could not remove native worker secret file %s: %s", args.secret_file, exc)
    if not isinstance(secret, str) or not secret.strip():
        parser.error(
            "a native worker requires a bearer credential: "
            "pass --secret, --secret-file, or set EYVAN_NATIVE_WORKER_SECRET"
        )

    import uvicorn

    from eyvan._internal.access_logging import uvicorn_log_config

    uvicorn.run(
        create_native_worker_app(
            state_dir=args.state_dir,
            secret=secret,
            systemd_transient=args.systemd_transient,
            systemd_exit_type_cgroup=exit_type_cgroup,
            runtime_env=runtime_env,
            runtime_container=runtime_container,
            container_artifact_mounts=artifact_mounts,
            **({"correlation_enabled": True} if correlation else {}),
        ),
        host=args.host,
        port=args.port,
        log_config=uvicorn_log_config(),
        **ssl_options,
    )
    return 0


__all__ = ("create_native_worker_app", "main")

if __name__ == "__main__":
    raise SystemExit(main())
