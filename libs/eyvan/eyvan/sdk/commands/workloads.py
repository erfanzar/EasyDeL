# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Workload submission and lifecycle commands for the Eyvan CLI."""

from __future__ import annotations

import hashlib
import importlib
import re
import sys
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

import click

from eyvan.sdk.commands import common as _c

if tp.TYPE_CHECKING:
    from datetime import timedelta

    from eyvan import records as _rec
    from eyvan._internal.json_types import JsonObject, JsonValue
    from eyvan.sdk.client.idempotency import IdempotencyKeyFactory
    from eyvan.sdk.commands.state import CliSession, RunTarget, WorkloadScope
    from eyvan.server.api import schemas as _sch

WorkloadAction = tp.Literal["cancel", "checkpoint", "retry"]
_WORKLOAD_ACTIONS: tuple[WorkloadAction, ...] = ("cancel", "checkpoint", "retry")
_ACTION_HEADLINES = {
    "cancel": "Cancelled",
    "checkpoint": "Asked for a checkpoint of",
    "retry": "Retrying",
    "kick": "Kicked",
}
_DEFAULT_MAX_RETRIES = 3
_EASYDEL_DEFAULT_BRANCH = "main"
_DEFAULT_MAX_FAN_OUT = 1000
_CAPACITY_CLASSES = ("reserved", "on_demand", "spot", "flex_start")
_CROSS_REGION_POLICIES = ("allow", "warn", "ban")
_PRIORITY_BANDS = ("batch", "interactive", "production")
_WORKLOAD_STATES = tuple(
    "pending admitted leased dispatching running checkpointing succeeded failed cancelling cancelled".split()
)
_LAZY_ATTRS = {"AutoscaleConfigCache": ("eyvan.capacity.autoscale", "AutoscaleConfigCache")}
F = tp.TypeVar("F", bound=tp.Callable[..., tp.Any])
T = tp.TypeVar("T")


def _imp(mod: str, *names: str) -> tp.Any:
    loaded = importlib.import_module(mod)
    return getattr(loaded, names[0]) if len(names) == 1 else tuple(getattr(loaded, n) for n in names)


def _records(*names: str) -> tp.Any:
    return _imp("eyvan.records", *names)


def _schemas(*names: str) -> tp.Any:
    return _imp("eyvan.server.api.schemas", *names)


def _mjson(model: tp.Any, *, exclude_unset: bool = False) -> tp.Any:
    return _imp("eyvan._internal.json_types", "model_json")(model, exclude_unset=exclude_unset)


def __getattr__(name: str) -> tp.Any:
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _imp(*_LAZY_ATTRS[name])
    globals()[name] = value
    return value


def _compose(*decs: tp.Callable[..., tp.Any]) -> tp.Callable[[F], F]:
    def wrapper(func: F) -> F:
        for dec in reversed(decs):
            func = dec(func)
        return func

    return wrapper


def _flag(*decls: str, help_text: str | None = None) -> tp.Callable[[F], F]:
    return click.option(*decls, is_flag=True, default=False, help=help_text)


def _int_opt(*decls: str, default: int = 0, help_text: str | None = None) -> tp.Callable[[F], F]:
    return click.option(*decls, type=int, default=default, show_default=True, help=help_text)


def _multi_opt(*decls: str, help_text: str | None = None, metavar: str | None = None) -> tp.Callable[[F], F]:
    return click.option(*decls, multiple=True, metavar=metavar, help=help_text)


def _choice_opt(
    *decls: str,
    choices: tuple[str, ...],
    default: str | None = None,
    help_text: str | None = None,
    multiple: bool = False,
) -> tp.Callable[[F], F]:
    kw: dict[str, tp.Any] = {
        "default": () if multiple else default,
        "show_default": default is not None and not multiple,
        "multiple": multiple,
        "help": help_text,
    }
    return click.option(*decls, type=click.Choice(choices), **kw)


def _is_int(v: object) -> tp.TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v: object) -> float:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0.0


def _str_opt(doc: tp.Mapping[str, tp.Any], key: str) -> str | None:
    return val if isinstance(val := doc.get(key), str) and val else None


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise click.ClickException(msg)


def _parse_models(payload: object, model_cls: type[T]) -> list[T]:
    val_err = _imp("pydantic", "ValidationError")
    out = []
    for item in (payload,) if isinstance(payload, dict) else (payload if isinstance(payload, list) else ()):
        if isinstance(item, dict):
            try:
                out.append(model_cls.model_validate(item))  # type: ignore[attr-defined]
            except val_err:
                continue
    return out


def _scoped_req(
    session: CliSession, org_id: str | None, project_id: str | None, schema_name: str, **fields: tp.Any
) -> tuple[WorkloadScope, tp.Any]:
    scope = session.workload_scope(org_id=org_id, project_id=project_id)
    req = _c.validated_model(_schemas(schema_name), org_id=scope.org_id, project_id=scope.project_id, **fields)
    return scope, req


def _resolve_cli_setup(
    *,
    setup: str | None,
    setup_url: str | None,
    easydel: bool = False,
    easydel_branch: str | None = None,
    accelerator: str = "tpu",
) -> _rec.WorkloadSetup | None:
    """Resolve ``--setup`` / ``--setup-url`` / ``--easydel`` into one ``WorkloadSetup``."""

    branch = easydel_branch if easydel_branch is not None else (_EASYDEL_DEFAULT_BRANCH if easydel else None)
    provided = [f for f, v in (("--setup", setup), ("--setup-url", setup_url), ("--easydel", branch)) if v is not None]
    if len(provided) > 1:
        raise click.UsageError(f"pass at most one of {', '.join(provided)}")
    if not provided:
        return None
    wl_setup = _records("WorkloadSetup")
    try:
        if setup is not None:
            stripped = setup.strip()
            is_file = False
            if stripped and "\n" not in stripped:
                try:
                    is_file = Path(stripped).expanduser().is_file()
                except OSError:
                    is_file = False
            if is_file:
                return _imp("eyvan.sdk.client.jobs", "SetupScript")(stripped).to_workload_setup()
            return wl_setup(script=setup)
        if setup_url is not None:
            return wl_setup(url=setup_url)
        setup_cls = _imp("eyvan.sdk.client.easydel_setup", "EasyDeLSetup")
        return setup_cls(branch=branch, accelerator=accelerator).to_workload_setup()
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _chip_request(chips: int | None, chip_indexes: tp.Sequence[int]) -> _rec.TpuChipRequest | None:
    """Return the chip request ``--chips`` / ``--chip-index`` describe, or ``None`` for the whole slice."""

    if chips is None and not chip_indexes:
        return None
    count = chips if chips is not None else len(chip_indexes)
    return _records("TpuChipRequest")(count=count, indexes=tuple(chip_indexes) if chip_indexes else None)


def _requirements(declared: tp.Sequence[str], path: Path | None) -> tuple[str, ...]:
    """Combine ``--with`` packages with a local requirements file, rejecting installer options."""

    packages = [item.strip() for item in declared if item.strip()]
    if path is not None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not (entry := re.split(r"(?:^|\s+)#", line, maxsplit=1)[0].strip()):
                continue
            if entry.startswith("-"):
                raise click.UsageError(
                    f"{path}: {entry!r} is an installer option, not a package. Eyvan ships the packages "
                    "themselves, so a file that redirects the install cannot travel with the job."
                )
            packages.append(entry)
    return tuple(dict.fromkeys(packages))


def _extract_runtime_inputs(
    opts: dict[str, tp.Any], *, accelerator: str
) -> tuple[tuple[str, ...], _rec.WorkloadSetup | None, _rec.CrossRegionTransferPolicy | None]:
    deps = _requirements(opts.pop("dependencies"), opts.pop("requirements_file"))
    setup = _resolve_cli_setup(
        setup=opts.pop("setup_script"),
        setup_url=opts.pop("setup_url"),
        easydel=opts.pop("install_easydel"),
        easydel_branch=opts.pop("easydel_branch"),
        accelerator=accelerator,
    )
    transfer = opts.pop("cross_region_transfer")
    ban = opts.pop("ban_cross_region_transfer")
    policy = None
    if ban or transfer is not None:
        pol_cls = _records("CrossRegionTransferPolicy")
        if ban and transfer is not None and transfer != pol_cls.BAN.value:
            raise click.UsageError(f"--ban-cross-region-transfer conflicts with --cross-region-transfer {transfer}")
        policy = pol_cls.BAN if ban else pol_cls(transfer)
    return deps, setup, policy


def _build_definition(
    *,
    name: str,
    command: str,
    cpu: float = 0.0,
    memory_gib: float = 0.0,
    gpu: int = 0,
    tpu: int = 0,
    replicas: int = 1,
    capacity_class: str = "on_demand",
    accelerator_type: str | None = None,
    **extra: tp.Any,
) -> _rec.WorkloadDefinition:
    cc_cls, cmd_cls, gang_cls, vec_cls, def_cls = _records(
        "CapacityClass", "CommandExecution", "ResourceGang", "ResourceVector", "WorkloadDefinition"
    )
    vec = vec_cls(cpu=float(cpu), memory_gib=float(memory_gib), gpu=gpu, tpu=tpu)
    return def_cls(
        name=name,
        execution=cmd_cls(kind="command", command=command),
        gang=gang_cls(replicas=replicas, per_replica=vec),
        capacity_class=cc_cls(capacity_class),
        accelerator_type=accelerator_type,
        **extra,
    )


@dataclass(frozen=True, slots=True)
class WorkloadCommandService:
    """Typed application service used by workload Click callbacks."""

    session: CliSession
    renderer: _c.JsonRenderer = field(default_factory=_c.JsonRenderer)
    keys: IdempotencyKeyFactory = field(
        default_factory=lambda: _imp("eyvan.sdk.client.idempotency", "IdempotencyKeyFactory")(prefix="cli")
    )

    def get(self, path: str, *, scope: WorkloadScope | None = None, **params: tp.Any) -> JsonValue:
        query = _c.compact_params(**params)
        if scope is not None:
            query = {"org_id": scope.org_id, "project_id": scope.project_id, **query}
        headers = None if scope is None else self.session.workload_headers(scope)
        return self.session.client.request("GET", path, params=query or None, headers=headers)

    def _emit_submission_receipt(self, response: JsonValue, *, fleet: str | None) -> None:
        if isinstance(response, dict) and isinstance(wid := response.get("id"), str) and wid:
            receipt_cls, out_cls = _imp("eyvan.sdk.job_receipt", "JobSubmissionReceipt", "JobTerminalOutput")
            out_cls(stream=click.get_text_stream("stderr")).submission(receipt_cls(workload_id=wid, fleet=fleet))

    @staticmethod
    def _workload_records(response: JsonValue) -> tuple[_rec.WorkloadRecord, ...]:
        return tuple(_parse_models(response, _records("WorkloadRecord")))

    def _record_queue_admission_denials(self, response: JsonValue) -> None:
        if not (records := self._workload_records(response)):
            return
        try:
            cache = sys.modules[__name__].AutoscaleConfigCache(self.session.autoscale_cache_dir)
            rec = _imp("eyvan.capacity.autoscale", "QueueAdmissionDenialRecorder")(cache)
            for r in records:
                rec.record_workload(r)
        except (OSError, ValueError):
            return

    def default_fleet(self, scope: WorkloadScope) -> str:
        """Use the active fleet, or infer the only submit-capable fleet."""

        active = self.session.active_context
        if active is not None and active.base_url == self.session.base_url and active.fleet is not None:
            return active.fleet
        payload = self.get("/api/v1/fleets", scope=scope)
        if not isinstance(payload, list) or not all(isinstance(f, str) for f in payload):
            raise click.ClickException(
                f"control plane at {self.session.base_url} returned an invalid fleet-name list; "
                "a version mismatch between this CLI and the plane is the usual cause -- align them "
                "(redeploy the plane, or upgrade this CLI) rather than retrying"
            )
        fleets = tuple(sorted(set(payload)))
        if len(fleets) == 1:
            return fleets[0]
        _require(bool(fleets), "no applied fleet is available; run `eyvan up` first")
        msg = f"multiple fleets are applied: {', '.join(fleets)}; run `eyvan use FLEET` once or use FLEET/TYPE"
        raise click.ClickException(msg)

    def _remote_workspace_artifact_root(
        self, scope: WorkloadScope, *, fleet_name: str | None = None, prefer_remote: bool | None = None
    ) -> str | None:
        prof_mod = "eyvan.capacity.providers.gcp.runtime.profile"
        prof_err, store_cls = _imp(prof_mod, "GcpNativeRuntimeProfileError", "GcpNativeRuntimeProfileStore")
        path_for = _imp("eyvan.capacity.providers.gcp.runtime.supervisor", "runtime_profile_path_for")
        try:
            ep = _imp("eyvan.sdk.client.endpoint", "ControlPlaneEndpoint").parse(self.session.base_url)
            root = (store_cls(path_for(ep)).load().artifact_root_uri or "").strip() if ep.is_loopback else ""
        except (ValueError, FileNotFoundError, prof_err):
            return None
        if not root or prefer_remote is not None:
            return root if root and prefer_remote else None
        if not fleet_name:
            return None
        try:
            payload = self.get("/api/v1/capacity", scope=scope)
        except Exception:
            return None
        pools = payload.get("pools") if isinstance(payload, dict) else None
        is_remote = isinstance(pools, list) and any(
            isinstance(p, dict)
            and p.get("fleet") == fleet_name
            and (_str_opt(p, "region") or "local").strip() != "local"
            for p in pools
        )
        return root if is_remote else None

    def _upload_workspace(
        self, root: Path, scope: WorkloadScope, *, fleet_name: str | None = None, prefer_remote: bool | None = None
    ) -> _rec.WorkspaceRef:
        ws_err, build_ws = _imp("eyvan._internal.workspace", "WorkspaceError", "build_workspace")
        ws_ref_cls = _records("WorkspaceRef")
        try:
            bundle = build_ws(root)
        except ws_err as exc:
            raise click.ClickException(str(exc)) from exc
        size_mb = f"{bundle.file_count} files, {bundle.size_bytes / 1e6:.1f} MB"
        remote = self._remote_workspace_artifact_root(scope, fleet_name=fleet_name, prefer_remote=prefer_remote)
        if remote is not None:
            uri = _imp("eyvan.artifacts", "artifact_store_from_uri")(remote).put_workspace(bundle.payload, bundle.sha256)
            click.echo(f"  workspace  {size_mb} ({uri})", err=True)
            return ws_ref_cls(uri=uri, sha256=bundle.sha256)
        hdrs = {"Content-Type": "application/gzip", "Idempotency-Key": f"workspace-{bundle.sha256}"}
        params = {"org_id": scope.org_id, "project_id": scope.project_id}
        self.session.client.request(
            "PUT", f"/api/v1/artifacts/workspaces/{bundle.sha256}", params=params, content=bundle.payload, headers=hdrs
        )
        click.echo(f"  workspace  {size_mb}", err=True)
        return ws_ref_cls(uri=_imp("eyvan.artifacts.managed", "workspace_uri")(bundle.sha256), sha256=bundle.sha256)

    def _resolve_spot(
        self, scope: WorkloadScope, selector: str, *, zone: str, pods: int, duration: int
    ) -> tuple[RunTarget, JsonObject, str]:
        from eyvan._internal.json_types import model_json
        from eyvan.capacity.intent import CapacityDecision, CapacityIntent
        from eyvan.domain.accelerators import parse_tpu_accelerator_type
        from eyvan.records import CapacityClass
        from eyvan.sdk.commands.state import RunTarget

        fleet, shape = RunTarget.split(selector)
        if parse_tpu_accelerator_type(shape) is None or not re.fullmatch(r"[a-z][a-z0-9-]*\d-[a-z]", zone):
            raise click.UsageError("--spot requires a TPU shape and an exact GCP --zone (for example us-east5-a)")
        active = self.session.active_context
        if fleet is None and active is not None and active.fleet is not None:
            raise click.ClickException("An active fleet is configured; specify FLEET/TYPE explicitly for --spot.")
        intent = CapacityIntent(
            accelerator_type=shape,
            zone=zone,
            capacity_class=CapacityClass.SPOT,
            pods=pods,
            estimated_duration_seconds=duration,
            fleet_name=fleet,
        )
        capacity = model_json(intent, exclude_none=True)
        response = self.session.client.request(
            "POST",
            "/api/v1/capacity/resolve",
            json={"org_id": scope.org_id, "project_id": scope.project_id, "capacity": capacity},
            headers=self.session.workload_headers(scope),
        )
        decision = CapacityDecision.model_validate(response)
        if decision.decision == "blocked" or decision.blocking_reasons:
            raise click.ClickException("Spot capacity blocked: " + "; ".join(decision.blocking_reasons))
        if (
            not decision.fleet_name
            or not decision.fingerprint
            or not decision.pool_id
            or decision.hourly_cost_usd is None
            or decision.estimated_cost_usd is None
        ):
            raise click.ClickException("Incomplete capacity decision; refusing to submit.")
        resolved = model_json(decision)
        if any(resolved.get(k) != v for k, v in capacity.items()):
            raise click.ClickException("Capacity decision does not match the requested placement.")
        target = RunTarget.parse(shape, default_fleet=decision.fleet_name)
        click.echo(
            f"Spot {decision.decision}: {target.fleet}/{shape} in {zone}; "
            f"${decision.hourly_cost_usd}/h, estimated ${decision.estimated_cost_usd}; supply not guaranteed.",
            err=True,
        )
        return target, capacity, decision.fingerprint

    def run(
        self, *, target_value: str, org_id: str | None, project_id: str | None, command: tuple[str, ...], **opts: tp.Any
    ) -> int:
        """Submit one pool-targeted command using context and fleet defaults."""

        val_err = _imp("pydantic", "ValidationError")
        scope = self.session.workload_scope(org_id=org_id, project_id=project_id)
        dry_run = opts.pop("dry_run", False)
        spot = opts.pop("spot", False)
        workspace = opts.pop("workspace", None)
        key = opts.pop("idempotency_key", None)
        wait = opts.pop("wait", True)
        try:
            if spot:
                target, capacity, fingerprint = self._resolve_spot(
                    scope,
                    target_value,
                    zone=opts["zone"],
                    pods=opts["pods"],
                    duration=opts["estimated_duration_seconds"],
                )
                if dry_run:
                    return 0
                opts.update(capacity=capacity, capacity_fingerprint=fingerprint)
            else:
                default_fleet = None if "/" in target_value else self.default_fleet(scope)
                target = _imp("eyvan.sdk.commands.state", "RunTarget").parse(target_value, default_fleet=default_fleet)
            ws_ref = self._upload_workspace(workspace, scope, fleet_name=target.fleet) if workspace is not None else None
            req = _imp("eyvan.sdk.client.requests", "pool_workload_request")(
                org_id=scope.org_id,
                project_id=scope.project_id,
                command=_c.shell_command(command),
                environment=_c.parse_environment(opts.pop("environment", ())),
                secret_mounts=_c.parse_environment(opts.pop("secret_mounts", ()), option="--secret"),
                metadata=None,
                workspace=ws_ref,
                priority_band=_records("PriorityBand")(opts.pop("priority_band", "interactive")),
                tpu_chips=_chip_request(opts.pop("chips", None), opts.pop("chip_indexes", ())),
                **opts,
            )
        except (val_err, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        headers = {**self.session.workload_headers(scope), "Idempotency-Key": self.keys.create("run", key)}
        path = f"/api/v1/fleets/{target.fleet}/node-types/{target.pool}/workloads"
        payload = _imp("eyvan.sdk.client.requests", "pool_request_json")(req) if spot else _mjson(req)
        resp = self.session.client.request("POST", path, json=payload, headers=headers)
        wid = resp.get("id") if isinstance(resp, dict) else None
        if not wait or not (isinstance(wid, str) and wid):
            self.renderer.emit(resp)
            self._emit_submission_receipt(resp, fleet=target.fleet)
            return 0
        self._emit_submission_receipt(resp, fleet=target.fleet)
        return self.follow(wid, collapse_setup=True)

    def follow(
        self, workload_id: str, *, since: timedelta | None = None, collapse_setup: bool = False, drain_only: bool = False
    ) -> int:
        out = _imp("eyvan.sdk.job_receipt", "JobTerminalOutput")(stream=click.get_text_stream("stderr"))
        follower = _imp("eyvan.sdk.follow", "WorkloadFollower")(
            client=self.session.client, output=out, write=click.echo, since=since, collapse_setup=collapse_setup
        )
        if drain_only:
            follower._drain(workload_id)
            return 0
        return follower.follow(workload_id).exit_code

    def post(self, path: str, op: str, req: tp.Any, *, scope: WorkloadScope, key: str | None) -> JsonValue:
        headers = {**self.session.workload_headers(scope), "Idempotency-Key": self.keys.create(op, key)}
        return self.session.client.request("POST", path, json=_mjson(req, exclude_unset=True), headers=headers)

    def _emit_workload_response(self, response: JsonValue) -> None:
        self._record_queue_admission_denials(response)
        self.renderer.emit(response)

    def submit(self, request: _sch.WorkloadSubmitRequest, *, scope: WorkloadScope, idempotency_key: str | None) -> None:
        resp = self.post("/api/v1/workloads", "workload", request, scope=scope, key=idempotency_key)
        self.renderer.emit(resp)
        self._emit_submission_receipt(resp, fleet=None)

    def submit_batch(
        self, request: _sch.BatchSubmitRequest, *, scope: WorkloadScope, idempotency_key: str | None
    ) -> None:
        self.renderer.emit(self.post("/api/v1/batches", "batch", request, scope=scope, key=idempotency_key))

    def submit_dag(self, request: _sch.DagSubmitRequest, *, scope: WorkloadScope, idempotency_key: str | None) -> None:
        self.renderer.emit(self.post("/api/v1/dags", "dag", request, scope=scope, key=idempotency_key))

    def list(self, scope: WorkloadScope, state: _rec.WorkloadState | None) -> None:
        self._emit_workload_response(
            self.get("/api/v1/workloads", scope=scope, state=None if state is None else state.value)
        )

    def show(self, workload_id: str, *, as_json: bool = False) -> None:
        resp = self.get(f"/api/v1/workloads/{workload_id}")
        self._record_queue_admission_denials(resp)
        if as_json or not (lines := _imp("eyvan.sdk.workload_summary", "render")(resp)):
            self.renderer.emit(resp)
            return
        _c.emit_lines((*lines, f"  timeline  eyvan workload timeline {workload_id}"))

    def process_status(self, workload_id: str) -> None:
        self.renderer.emit(self.get(f"/api/v1/workloads/{workload_id}/process-status"))

    def timeline(self, workload_id: str, *, org_id: str | None, project_id: str | None, limit: int) -> None:
        ev_cls = _records("AuditEvent")
        (render_tl, build_tl) = _imp("eyvan.sdk.timeline", "render", "timeline")
        scope = self.session.workload_scope(org_id=org_id, project_id=project_id)
        rec = self.get(f"/api/v1/workloads/{workload_id}")
        raw_ev = self.get("/api/v1/events", scope=scope, entity_type="workload", entity_id=workload_id, limit=limit)
        events = _parse_models(raw_ev, ev_cls)
        leases = self.get("/api/v1/leases", scope=scope, workload_id=workload_id)
        rec_ids = (
            (rec["lease_ids"] if isinstance(rec.get("lease_ids"), list) else [rec.get("lease_id")])
            if isinstance(rec, dict)
            else []
        )
        l_ids = [v for v in rec_ids if isinstance(v, str)]
        l_ids.extend(
            x["id"]
            for x in (leases if isinstance(leases, list) else ())
            if isinstance(x, dict) and isinstance(x.get("id"), str)
        )
        for lid in dict.fromkeys(l_ids):
            raw = self.get("/api/v1/events", scope=scope, entity_type="lease", entity_id=lid, limit=limit)
            events.extend(_parse_models(raw, ev_cls))
        _c.emit_lines(render_tl(build_tl(events)))

    def cost(
        self, workload_id: str, *, org_id: str | None, project_id: str | None, on_demand_hourly: float | None
    ) -> None:
        del org_id, project_id
        spend_cls, spend_render = _imp("eyvan.sdk.spend", "RunSpend", "render")
        doc = self.get(f"/api/v1/workloads/{workload_id}/cost", on_demand_hourly=on_demand_hourly)
        if not isinstance(doc, dict):
            raise click.ClickException(
                f"control plane at {self.session.base_url} returned an invalid cost document; "
                "a version mismatch between this CLI and the plane is the usual cause -- align them "
                "(redeploy the plane, or upgrade this CLI) rather than retrying"
            )
        hrs = doc.get("accelerator_hours")
        od = doc.get("on_demand_hourly")
        accel = (
            {str(k): _num(v) for k, v in hrs.items() if isinstance(v, int | float) and not isinstance(v, bool)}
            if isinstance(hrs, dict)
            else {}
        )
        spend = spend_cls(
            accelerator_hours=accel,
            settled=_num(doc.get("settled")),
            priced=bool(doc.get("priced")),
            reserved=_num(doc.get("reserved")),
            leases=int(_num(doc.get("leases"))),
        )
        kw = {
            "shape": _str_opt(doc, "shape"),
            "capacity_class": _str_opt(doc, "capacity_class"),
            "on_demand_hourly": None if od is None else _num(od),
            "on_demand_source": str(doc.get("on_demand_source") or ""),
        }
        _c.emit_lines(
            spend_render(str(doc.get("workload_id") or workload_id), str(doc.get("state") or "unknown"), spend, **kw)
        )

    def explain(self, workload_id: str) -> None:
        resp = self.get(f"/api/v1/workloads/{workload_id}/explain")
        self._emit_explanation_summary(resp)
        self.renderer.emit(resp)

    @staticmethod
    def _emit_explanation_summary(response: JsonValue) -> None:
        stream = click.get_text_stream("stderr")
        if not _imp("eyvan.sdk.terminal", "stream_is_terminal")(stream) or not isinstance(response, dict):
            return
        try:
            exp = _records("WorkloadExplanation").model_validate(response)
        except _imp("pydantic", "ValidationError"):
            return
        lines = [
            f"Eyvan: {exp.workload_id} is {exp.state.value}",
            f"  verdict     {'placeable now' if exp.placeable else 'not placeable'}",
        ]
        if exp.placement_cell_id is not None:
            lines.append(f"  cell        {exp.placement_cell_id}")
        if exp.message:
            lines.append(f"  reason      {f'{exp.code.value}: ' if exp.code is not None else ''}{exp.message}")
        if exp.considered_cell_count:
            omitted = exp.truncated_cell_count
            suffix = f" (showing {len(exp.cells)}, {omitted} not shown)" if omitted else ""
            lines.append(f"  cells       {exp.considered_cell_count} rejected{suffix}")
            lines.extend(f"    {c.cell_id}  {c.code.value}  {c.message}" for c in exp.cells)
        if exp.candidate_zones:
            lines.append("  zones")
            for z in exp.candidate_zones:
                pairs = (
                    (z.free_owned_cells, "already yours"),
                    (z.free_shared_cells, "free"),
                    (z.cooling_cells, "cooling"),
                    (z.consecutive_failures, "consecutive failures"),
                )
                summary = ", ".join(f"{n} {lbl}" for n, lbl in pairs if n) or "nothing free, nothing failing"
                lines.append(f"    {'->' if z.preferred else '  '} {z.zone or z.pool_id}  {summary}")
        if exp.autoscale_block_reason is not None:
            lines.append(f"  autoscale   {exp.autoscale_block_reason.value}")
        if exp.queue_admission_denial is not None:
            lines.append(f"  queue       admission denied for {exp.queue_admission_denial}")
        click.echo("\n".join(lines), file=stream)

    def _mutate_call(self, workload_id: str, action: str, idempotency_key: str | None) -> JsonValue:
        if action == "kick":
            return self.session.client.request("POST", f"/api/v1/workloads/{workload_id}/kick")
        headers = {"Idempotency-Key": self.keys.create(action, idempotency_key)}
        return self.session.client.request("POST", f"/api/v1/workloads/{workload_id}/{action}", headers=headers)

    def mutate(
        self, workload_id: str, action: str, idempotency_key: str | None = None, *, as_json: bool = False
    ) -> None:
        fields = None if action == "kick" else ("state", "attempt", "failure_reason")
        resp = self._mutate_call(workload_id, action, idempotency_key)
        _c.emit_result(self.renderer, resp, f"{_ACTION_HEADLINES[action]} {workload_id}", as_json=as_json, fields=fields)

    def matching(self, prefix: str, *, scope: WorkloadScope) -> tuple[_rec.WorkloadRecord, ...]:
        if not prefix.strip():
            raise click.UsageError("--prefix must not be empty")
        records = self._workload_records(self.get("/api/v1/workloads", scope=scope))
        return tuple(w for w in records if w.id.startswith(prefix) or w.spec.name.startswith(prefix))

    def resolve(self, reference: str, *, org_id: str | None, project_id: str | None) -> str:
        if reference.startswith("wl_") and len(reference) == 35 and all(c in "0123456789abcdef" for c in reference[3:]):
            return reference
        try:
            cands = self.matching(reference, scope=self.session.workload_scope(org_id=org_id, project_id=project_id))
        except Exception:
            return reference
        if len(cands) <= 1:
            return cands[0].id if cands else reference
        shown = ", ".join(f"{w.id} ({w.spec.name})" for w in cands[:5])
        more = "" if len(cands) <= 5 else f", and {len(cands) - 5} more"
        msg = f"{reference!r} matches {len(cands)} workloads: {shown}{more}; pass one of the full workload ids instead"
        raise click.ClickException(msg)

    def mutate_prefix(
        self,
        prefix: str,
        action: str,
        *,
        scope: WorkloadScope,
        confirmed: bool,
        idempotency_key: str | None = None,
        as_json: bool = False,
    ) -> None:
        matches = self.matching(prefix, scope=scope)
        _require(bool(matches), f"no workload in {scope.org_id}/{scope.project_id} starts with {prefix!r}")
        if len(matches) > 1 and not confirmed:
            for m in matches:
                click.echo(f"  {m.id}  {m.state.value:<12}{m.spec.name}", err=True)
            raise click.ClickException(f"{action} would apply to {len(matches)} workloads; pass --yes to confirm")
        is_kick = action == "kick"
        digest = "" if is_kick else hashlib.sha256(self.keys.create(action, idempotency_key).encode()).hexdigest()
        out: list[JsonValue] = []
        for m in matches:
            key = None if is_kick else f"{action}-{m.id}-{digest}"
            if as_json:
                out.append(self._mutate_call(m.id, action, key))
            else:
                self.mutate(m.id, action, key, as_json=False)
        if as_json:
            self.renderer.emit(out)


def _resource_options(
    *, default_cpu: float = 1.0, default_mem: float = 1.0, include_provider_region: bool = False
) -> tp.Callable[[F], F]:
    opts: list[tp.Callable[[F], F]] = [
        click.option("--cpu", type=float, default=default_cpu, show_default=True),
        click.option("--memory-gib", type=float, default=default_mem, show_default=True),
        _int_opt("--gpu"),
        _int_opt("--tpu"),
        _int_opt("--replicas", default=1),
        _choice_opt("--capacity-class", choices=_CAPACITY_CLASSES, default="on_demand"),
        click.option("--accelerator-type"),
    ]
    if include_provider_region:
        opts.extend((click.option("--provider"), click.option("--region")))
    return _compose(*opts)


def _runtime_options() -> tp.Callable[[F], F]:
    req_p = click.Path(exists=True, dir_okay=False, path_type=Path)
    ws_p = click.Path(exists=True, file_okay=False, path_type=Path)
    return _compose(
        _multi_opt("--env", "environment", metavar="KEY=VALUE", help_text="Environment variable (repeatable)."),
        _multi_opt("--secret", "secret_mounts", metavar="NAME=REFERENCE", help_text="Mount a secret by reference."),
        _multi_opt("--with", "dependencies", metavar="PACKAGE", help_text="Install package before command runs."),
        click.option("--with-requirements", "requirements_file", type=req_p, help="Install packages from file."),
        click.option("--workspace", type=ws_p, is_flag=False, flag_value=".", default=None, help="Upload directory."),
        click.option("--setup", "setup_script", help="Bash setup step run on each host (inline or local file)."),
        click.option("--setup-url", "setup_url", metavar="HTTPS_URL", help="HTTPS URL of bash setup script."),
        _flag("--easydel", "install_easydel", help_text=f"Install EasyDeL ({_EASYDEL_DEFAULT_BRANCH!r})."),
        click.option("--easydel-branch", "easydel_branch", default=None, metavar="REF", help="EasyDeL git ref."),
        _int_opt("--max-failure-retries", help_text="Retries for non-zero job exit."),
        _flag("--checkpointable", help_text="Job supports checkpointing on preemption."),
        click.option("--checkpoint-hook", help="Command run on cell to write a checkpoint before stop."),
        click.option("--checkpoint-output-uri", help="Where the checkpoint hook writes, normally a gs:// prefix."),
        _flag("--can-submit-children", help_text="Allow job to submit child workloads."),
        _choice_opt("--priority-band", choices=_PRIORITY_BANDS, default="interactive", help_text="Scheduling band."),
        _int_opt("--intra-band-priority", help_text="Rank within band; higher wins."),
        _multi_opt("--named-asset", "named_assets", help_text="Large input hint for cell placement."),
        _choice_opt("--cross-region-transfer", choices=_CROSS_REGION_POLICIES, help_text="Cross-region GCS policy."),
        _flag("--ban-cross-region-transfer", help_text="Shorthand for --cross-region-transfer ban."),
    )


@click.command("run")
@click.argument("target", required=False)
@click.option("--tpu", "tpu_type", metavar="TYPE", help="TPU shape to run on, for example v6e-8.")
@click.option("--gpu", "gpu_type", metavar="TYPE", help="GPU shape to run on, for example nvidia-tesla-a100.")
@_flag("--cpu", "cpu_only", help_text="Run on CPU capacity.")
@_flag("--spot", help_text="Resolve Spot TPU capacity in the exact --zone, allowing creation if needed.")
@_flag("--dry-run", help_text="Preview --spot capacity and cost without submitting a job.")
@_int_opt("--pods", default=1, help_text="Number of slices to allocate atomically.")
@click.option("--chips", type=int, default=None, help="Run on this many chips of one TPU host.")
@click.option("--chip-index", "chip_indexes", type=int, multiple=True, help="Global TPU chip index (repeatable).")
@click.option("--zone", help="Pin this job to one zone.")
@_c.scope_options()
@click.option("--name")
@_int_opt("--max-retries", default=_DEFAULT_MAX_RETRIES)
@_c.idempotency_option()
@_int_opt("--checkpoint-grace-seconds", help_text="Checkpoint hook grace period (s).")
@_int_opt("--duration-s", "estimated_duration_seconds", default=3600, help_text="Expected duration (s).")
@_flag("--no-wait", "no_wait", help_text="Print submission JSON and return immediately.")
@_runtime_options()
@click.argument("command", nargs=-1, required=False, type=click.UNPROCESSED)
@click.pass_obj
def run_workload(session: CliSession, **opts: tp.Any) -> None:
    """Queue COMMAND on hardware you name, or on TYPE / FLEET/TYPE."""

    target = opts.pop("target")
    command = opts.pop("command")
    no_wait = opts.pop("no_wait")
    tpu_type = opts.pop("tpu_type")
    gpu_type = opts.pop("gpu_type")
    cpu_only = opts.pop("cpu_only")
    hw = (("--tpu", tpu_type), ("--gpu", gpu_type), ("--cpu", "cpu" if cpu_only else None))
    named = {f: v for f, v in hw if v is not None}
    if len(named) > 1:
        raise click.UsageError(f"pass exactly one of {', '.join(sorted(named))}; a job runs on one kind of hardware")
    if named:
        command = (target, *command) if target is not None else command
        target = next(iter(named.values()))
    if not command or target is None:
        raise click.UsageError("Missing argument 'COMMAND...'.")
    accel = "cuda" if gpu_type is not None else "cpu" if cpu_only else "tpu"
    if opts["dry_run"] and not opts["spot"]:
        raise click.UsageError("--dry-run requires --spot and an exact --zone")
    if opts["spot"] and (accel != "tpu" or not opts["zone"]):
        raise click.UsageError("--spot requires a TPU shape and an exact --zone")
    if opts["spot"] and (opts["chips"] is not None or opts["chip_indexes"]):
        raise click.UsageError("--spot requires a whole TPU pool; remove --chips and --chip-index")
    if not opts["dry_run"]:
        deps, setup, policy = _extract_runtime_inputs(opts, accelerator=accel)
        opts.update(dependencies=deps, setup=setup, cross_region_transfer_policy=policy)
    if code := WorkloadCommandService(session).run(target_value=target, command=command, wait=not no_wait, **opts):
        raise SystemExit(code)


def _failed_exec_ranks(response: JsonValue) -> list[int]:
    """Return the ranks whose exec was refused, unreachable, or exited non-zero."""

    def failed(res: object) -> bool:
        if not isinstance(res, dict):
            return False
        code = res.get("exit_code")
        if res.get("error") is not None or res.get("observed") is False or (_is_int(code) and code != 0):
            return True
        hosts = res.get("ranks")
        return isinstance(hosts, list) and any(failed(h.get("result")) for h in hosts if isinstance(h, dict))

    results = response.get("results") if isinstance(response, dict) else None
    if not isinstance(results, list):
        return []
    return [
        item["rank"] if isinstance(item.get("rank"), int) else idx
        for idx, item in enumerate(results)
        if isinstance(item, dict) and failed(item)
    ]


@click.command("exec")
@click.argument("workload_id")
@click.option("--rank", type=int, default=None, help="Run on one rank only. Omitted runs on every rank.")
@click.option("--timeout", "timeout_s", type=float, default=30.0, show_default=True)
@click.argument("command", nargs=-1, required=True, type=click.UNPROCESSED)
@_c.json_option()
@click.pass_obj
def exec_in_workload(
    session: CliSession, workload_id: str, rank: int | None, timeout_s: float, command: tuple[str, ...], as_json: bool
) -> None:
    """Run COMMAND beside a running workload, on every rank by default."""

    def render_entry(label: str, entry: object) -> None:
        if not isinstance(entry, dict):
            return
        if entry.get("output_suppressed") is True:
            click.echo(f"[{label}] output suppressed")
        elif entry.get("error") is not None:
            click.echo(f"[{label}] error: {entry['error']}", err=True)
        elif entry.get("observed") is False:
            click.echo(f"[{label}] unobserved: {entry.get('detail') or 'unobserved'}", err=True)
        else:
            code = entry.get("exit_code")
            click.echo(f"[{label}] exit={code}" if _is_int(code) else f"[{label}]")
            for key, is_err in (("stdout", False), ("stderr", True)):
                if isinstance(text := entry.get(key), str) and text:
                    click.echo(text, err=is_err, nl=not text.endswith("\n"))

    svc = WorkloadCommandService(session)
    body = {"command": list(command), "timeout_s": timeout_s, "rank": rank}
    resp = session.client.request("POST", f"/api/v1/workloads/{workload_id}/exec", json=body)
    if isinstance(resp, dict) and resp.get("output_suppressed") is True and resp.get("results") == []:
        _c.emit_result(svc.renderer, resp, "Exec not available", as_json=as_json)
        click.echo("exec is not available for workloads with secret mounts; nothing ran", err=True)
        raise SystemExit(1)
    if as_json:
        svc.renderer.emit(resp)
    else:
        click.echo(f"Ran {' '.join(command)} on {'every rank' if rank is None else f'rank {rank}'}")
        items = resp["results"] if isinstance(resp, dict) and isinstance(resp.get("results"), list) else ()
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            lbl = f"rank {item['rank'] if _is_int(item.get('rank')) else idx}"
            if isinstance(hosts := item.get("ranks"), list) and hosts:
                for hi, h in enumerate(hosts):
                    if isinstance(h, dict):
                        render_entry(f"{lbl}.{h['rank'] if _is_int(h.get('rank')) else hi}", h.get("result"))
            else:
                render_entry(lbl, item)
    if failed := _failed_exec_ranks(resp):
        click.echo(f"exec failed on rank(s) {', '.join(str(i) for i in failed)}", err=True)
        raise SystemExit(1)


@click.group("workload")
def workload() -> None:
    """Submit and operate whole workloads."""


def _id_cmd(name: str, help_text: str, handler: tp.Callable[..., None], *opts: tp.Callable[[F], F]) -> click.Command:
    return _compose(workload.command(name, help=help_text), click.argument("workload_id"), *opts, click.pass_obj)(
        handler
    )


def _svc_cmd(name: str, method: str, help_text: str, *opts: tp.Callable[[F], F], **fixed: tp.Any) -> click.Command:
    def cb(session: CliSession, workload_id: str, **kw: tp.Any) -> None:
        getattr(WorkloadCommandService(session), method)(workload_id, **fixed, **kw)

    return _id_cmd(name, help_text, cb, *opts)


def _table_cmd(
    method: str, path_tpl: str, name: str, help_text: str, json_help: str, empty_tpl: str, spec: str
) -> click.Command:
    def cb(session: CliSession, workload_id: str, as_json: bool) -> None:
        resp = session.client.request(method, path_tpl.format(workload_id=workload_id))
        if as_json or not isinstance(resp, list):
            _c.emit_json(resp)
            return
        col_cls, fld = _imp("eyvan.sdk.tables", "Column", "field")
        cols = tuple(col_cls(lbl, fld(*p.split(".")), align=a) for lbl, p, a in (s.split(":") for s in spec.split()))
        _c.emit_table(resp, cols, as_json=False, empty=empty_tpl.format(workload_id=workload_id))

    return _id_cmd(name, help_text, cb, _c.json_option(json_help))


def _progress_cb(
    session: CliSession, workload_id: str, org_id: str | None, project_id: str | None, as_json: bool
) -> None:
    svc = WorkloadCommandService(session)
    wid = svc.resolve(workload_id, org_id=org_id, project_id=project_id)
    resp = session.client.request("GET", f"/api/v1/workloads/{wid}/progress")
    if as_json or not isinstance(resp, dict):
        svc.renderer.emit(resp)
        return
    phase = str(resp.get("phase") or "")
    hdr = f"{resp.get('workload_id') or ''}  {resp.get('workload_state') or 'unknown'}"
    lines = [f"{hdr}  ({phase})" if phase else hdr]
    if isinstance(pool := resp.get("pool"), dict) and (
        pid := pool.get("pool_id") or pool.get("fleet_name") or pool.get("id")
    ):
        ps = pool.get("state") or pool.get("status")
        lines.append(f"  pool      {pid}{f' ({ps})' if ps else ''}")
    if (
        isinstance(cap := resp.get("capacity"), dict)
        and _is_int(cap.get("ready_cells"))
        and _is_int(cap.get("total_cells"))
    ):
        lines.append(f"  capacity  {cap['ready_cells']}/{cap['total_cells']} ready cells")
    for lbl, key in (
        ("reason", "scheduling_reason"),
        ("failure", "failure_reason"),
        ("blocked", "autoscale_block_reason"),
    ):
        if val := _str_opt(resp, key):
            lines.append(f"  {lbl:<8}  {val}")
    fmt_prog = _imp("eyvan.sdk.workload_summary", "format_user_progress")
    _c.emit_lines([*lines, *(f"  progress  {e}" for e in fmt_prog(resp.get("user_progress")))])


def _log_page_cb(session: CliSession, workload_id: str, after: str, limit: int) -> None:
    params = {"after": after, "limit": str(limit)}
    _c.emit_json(session.client.request("GET", f"/api/v1/workloads/{workload_id}/log-page", params=params))


_table_cmd(
    "GET",
    "/api/v1/workloads/{workload_id}/children",
    "children",
    "List the workloads one workload submitted or fanned out to.",
    "Emit the child workload records as JSON.",
    "No child workloads for {workload_id}.",
    "id:id:< name:spec.name:< state:state:< attempt:attempt:> pool:assigned_pool_id:<",
)
_table_cmd(
    "GET",
    "/api/v1/workloads/{workload_id}/endpoints",
    "endpoints",
    "List the addresses a service's replicas registered.",
    "Emit the endpoint records as JSON.",
    "No active endpoints for {workload_id}.",
    "workload:workload_id:< endpoint:endpoint:< revision:revision:<",
)
_id_cmd(
    "progress",
    "Show autoscaling, worker, and in-job progress for WORKLOAD_ID.",
    _progress_cb,
    _c.scope_options(),
    _c.json_option("Emit the progress document as JSON."),
)
_after_opt = click.option("--after", default="", help="Resume cursor from a previous page.")
_id_cmd(
    "log-page",
    "Read one structured, per-rank page of a workload's logs.",
    _log_page_cb,
    _after_opt,
    _int_opt("--limit", default=200),
)
_svc_cmd("get", "show", "Get one workload record.", as_json=True)
_st_opt = _c.json_option("Emit the durable record instead of a summary.")
workload_status = _svc_cmd(
    "status", "show", "Show what one workload is, what it runs, and why it is or is not running.", _st_opt
)
_tl_opt = _int_opt("--limit", default=200, help_text="Most events to read per entity.")
_svc_cmd(
    "timeline",
    "timeline",
    "Show what happened to WORKLOAD_ID, in order, with elapsed times.",
    _c.scope_options(),
    _tl_opt,
)
_od_opt = click.option("--on-demand-price", "on_demand_hourly", type=float, help="On-demand price per accelerator-hour.")
_svc_cmd(
    "cost", "cost", "Show what WORKLOAD_ID cost, and what it would have cost on demand.", _c.scope_options(), _od_opt
)
workload_explain = _svc_cmd("explain", "explain", "Explain why one workload is or is not currently placeable.")
workload_process_status = _svc_cmd(
    "process-status", "process_status", "Show live process detail for a workload attempt."
)


@workload.command("estimate")
@_c.scope_options()
@click.option("--name", default="estimate", show_default=True)
@click.option("--command", default="true", show_default=True, help="Not run; a spec needs one to validate.")
@_resource_options(include_provider_region=True)
@_int_opt("--duration-s", "estimated_duration_seconds", default=3600, help_text="Expected duration (s).")
@click.pass_obj
def estimate_workload(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Ask what a workload would cost before submitting it."""

    spec = _c.validated_model(_build_definition, **opts)
    scope, req = _scoped_req(session, org_id, project_id, "WorkloadEstimateRequest", spec=spec)
    hdrs = session.workload_headers(scope)
    _c.emit_json(session.client.request("POST", "/api/v1/workloads/estimate", json=_mjson(req), headers=hdrs))


@workload.command("submit")
@_c.scope_options()
@click.option("--name", required=True)
@click.option("--command", required=True)
@_resource_options(include_provider_region=True)
@_choice_opt(
    "--additional-capacity-class",
    "additional_capacity_classes",
    choices=_CAPACITY_CLASSES,
    multiple=True,
    help_text="Fallback capacity classes in preference order.",
)
@_multi_opt("--allowed-region", "allowed_regions", help_text="Allowed regions (exclusive with --region).")
@_multi_opt("--allowed-zone", "allowed_zones", help_text="Allowed zones.")
@_multi_opt("--allowed-accelerator-type", "allowed_accelerator_types", help_text="Allowed accelerator types.")
@click.option("--required-executor")
@_int_opt("--max-retries")
@_int_opt("--max-preemption-retries", default=10, help_text="Restarts allowed after preemption.")
@_runtime_options()
@_c.idempotency_option()
@click.pass_obj
def submit_workload(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Submit a workload with explicit resource and placement intent."""

    cc_cls, band_cls = _records("CapacityClass", "PriorityBand")
    key = opts.pop("idempotency_key")
    ws = opts.pop("workspace")
    svc = WorkloadCommandService(session)
    scope = session.workload_scope(org_id=org_id, project_id=project_id)
    mounts = _c.parse_environment(opts.pop("secret_mounts"), option="--secret")
    env_map = _c.parse_environment(opts.pop("environment"))
    tpu = opts["tpu"]
    gpu = opts["gpu"]
    provider = opts["provider"]
    deps, setup, policy = _extract_runtime_inputs(opts, accelerator="tpu" if tpu > 0 else "cuda" if gpu > 0 else "cpu")
    prefer_remote = bool(provider == "gcp" or tpu > 0 or gpu > 0)
    ws_ref = svc._upload_workspace(ws, scope, prefer_remote=prefer_remote) if ws is not None else None
    extras = _c.compact_params(
        workspace=ws_ref,
        environment=env_map or None,
        dependencies=deps or None,
        setup=setup,
        cross_region_transfer_policy=policy,
    )
    add_cc = tuple(cc_cls(v) for v in opts.pop("additional_capacity_classes"))
    band = band_cls(opts.pop("priority_band"))
    spec = _c.validated_model(
        _build_definition, additional_capacity_classes=add_cc, priority_band=band, secret_mounts=mounts, **opts, **extras
    )
    req = _c.validated_model(
        _schemas("WorkloadSubmitRequest"), org_id=scope.org_id, project_id=scope.project_id, spec=spec
    )
    svc.submit(req, scope=scope, idempotency_key=key)


@workload.command("submit-batch")
@_c.scope_options()
@click.option("--name", required=True)
@click.option("--command", required=True)
@click.option("--count", type=int, required=True, help="Number of tasks to create.")
@click.option("--name-prefix", default="", help="Task names become {prefix}-{index}; defaults to --name.")
@_resource_options(default_cpu=0.0, default_mem=0.0)
@_int_opt("--max-fan-out", default=_DEFAULT_MAX_FAN_OUT)
@_c.idempotency_option()
@click.pass_obj
def submit_batch(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Submit an array of N identical tasks, each with EYVAN_BATCH_INDEX set."""

    key = opts.pop("idempotency_key")
    batch_kw = {k: opts.pop(k) for k in ("count", "name_prefix", "max_fan_out")}
    tmpl = _c.validated_model(_build_definition, **opts)
    scope, req = _scoped_req(session, org_id, project_id, "BatchSubmitRequest", template=tmpl, **batch_kw)
    WorkloadCommandService(session).submit_batch(req, scope=scope, idempotency_key=key)


@workload.command("submit-dag")
@_c.scope_options()
@click.option(
    "--file",
    "pipeline_file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="YAML or JSON pipeline document.",
)
@click.option("--name-prefix", default="", help="Node names become {prefix}-{node}.")
@_int_opt("--max-fan-out", default=_DEFAULT_MAX_FAN_OUT)
@_c.idempotency_option()
@click.pass_obj
def submit_dag(session: CliSession, org_id: str | None, project_id: str | None, **opts: tp.Any) -> None:
    """Submit a pipeline of dependent workloads from a file, in one transaction."""

    yaml_mod = importlib.import_module("yaml")
    val_err = _imp("pydantic", "ValidationError")
    node_cls = _schemas("DagNodeRequest")
    pipeline_file = opts.pop("pipeline_file")
    key = opts.pop("idempotency_key")
    try:
        with Path(pipeline_file).expanduser().open(encoding="utf-8") as stream:
            doc = yaml_mod.safe_load(stream)
    except (OSError, yaml_mod.YAMLError) as exc:
        raise click.ClickException(f"could not read {pipeline_file}: {exc}") from exc
    _require(
        isinstance(doc, dict) and isinstance(doc.get("nodes"), list),
        "pipeline file must be a mapping with a 'nodes' list",
    )
    nodes: list[_sch.DagNodeRequest] = []
    for idx, entry in enumerate(doc["nodes"]):
        _require(isinstance(entry, dict), f"pipeline node {idx} must be a mapping")
        name = entry.get("name")
        cmd = entry.get("command")
        _require(
            isinstance(name, str) and isinstance(cmd, str),
            f"pipeline node {idx} needs string 'name' and 'command' fields",
        )
        deps = entry.get("depends_on", [])
        res = entry.get("resources", {})
        _require(
            isinstance(deps, list) and all(isinstance(i, str) for i in deps),
            f"pipeline node {name!r}: 'depends_on' must be a list of node names",
        )
        _require(isinstance(res, dict), f"pipeline node {name!r}: 'resources' must be a mapping")
        try:
            kw = {k: res[k] for k in ("cpu", "memory_gib", "gpu", "tpu") if k in res} | {
                k: entry[k] for k in ("replicas", "capacity_class", "accelerator_type") if k in entry
            }
            nodes.append(
                node_cls(name=name, template=_build_definition(name=name, command=cmd, **kw), depends_on=tuple(deps))
            )
        except (val_err, ValueError) as exc:
            raise click.ClickException(f"pipeline node {name!r}: {exc}") from exc
    scope, req = _scoped_req(session, org_id, project_id, "DagSubmitRequest", nodes=tuple(nodes), **opts)
    WorkloadCommandService(session).submit_dag(req, scope=scope, idempotency_key=key)


@workload.command("list")
@_c.scope_options()
@_choice_opt("--state", choices=_WORKLOAD_STATES)
@click.pass_obj
def list_workloads(session: CliSession, org_id: str | None, project_id: str | None, state: str | None) -> None:
    """List workloads in a project, optionally filtered by lifecycle state."""

    scope = session.workload_scope(org_id=org_id, project_id=project_id)
    WorkloadCommandService(session).list(scope, None if state is None else _records("WorkloadState")(state))


def _priority_options() -> tp.Callable[[F], F]:
    def exact_id(ctx: click.Context, param: click.Parameter, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
            raise click.BadParameter("expected an exact workload ID", ctx, param)
        return value

    return _compose(
        click.argument("workload_id", callback=exact_id),
        click.option("--band", required=True, type=click.Choice((*_PRIORITY_BANDS, "debug", "short"))),
        click.option("--intra-band-priority", required=True, type=click.IntRange(0, 1000)),
        click.option("--reason", required=True),
        click.option(
            "--expires-at",
            help="Future ISO 8601 timestamp with timezone. Required within these limits: debug (15 minutes), "
            "short (30 minutes), interactive (1 hour), production (7 days). Optional for batch (7 days).",
        ),
    )


@workload.command("priority-preview")
@_priority_options()
@click.pass_obj
def preview_priority(session: CliSession, workload_id: str, **proposal: JsonValue) -> None:
    """Compare current and proposed queue priority without applying it."""
    _c.emit_json(session.client.request("POST", f"/api/v1/workloads/{workload_id}/priority/preview", json=proposal))


@workload.command("reprioritize")
@_priority_options()
@click.option("--expected-generation", required=True, type=click.IntRange(min=1))
@click.option("--expected-revision", required=True, type=click.IntRange(min=0))
@click.option("--idempotency-key", required=True, help="Retry the identical request with this same key.")
@click.option("--confirm", is_flag=True, required=True, help="Apply the reviewed priority change.")
@click.pass_obj
def reprioritize(
    session: CliSession, workload_id: str, idempotency_key: str, confirm: bool, **change: JsonValue
) -> None:
    """Apply a pending workload's priority change using the generation and revision from priority-preview."""
    source = click.get_current_context().get_parameter_source("confirm")
    if not confirm or source != click.core.ParameterSource.COMMANDLINE:
        raise click.UsageError("Explicit --confirm is required.")
    if not re.fullmatch(r"[!-~]{1,200}", idempotency_key):
        raise click.BadParameter("expected 1-200 visible ASCII characters", param_hint="--idempotency-key")
    change["confirm"] = confirm
    receipt = session.client.request(
        "POST", f"/api/v1/workloads/{workload_id}/priority", json=change, headers={"Idempotency-Key": idempotency_key}
    )
    _c.emit_json(receipt)


@workload.command("watch")
@click.argument("workload_id")
@click.option("--destination-id", default="inbox", show_default=True, help="Approved ID from workload watches.")
@click.option("--event-type", "event_types", multiple=True, help="Filter by workload.* action. Repeat to include more.")
@click.option("--ttl-seconds", default=604800, show_default=True, type=click.IntRange(1, 2592000))
@_c.idempotency_option("Reuse this key to recover a watch if the response is lost.")
@_c.scope_options()
@click.pass_obj
def watch_workload(
    session: CliSession,
    workload_id: str,
    destination_id: str,
    event_types: tuple[str, ...],
    ttl_seconds: int,
    idempotency_key: str | None,
    org_id: str | None,
    project_id: str | None,
) -> None:
    """Subscribe to future events in your personal inbox. Save the returned watch_id."""
    resolved = WorkloadCommandService(session).resolve(workload_id, org_id=org_id, project_id=project_id)
    body = _c.scoped_params(
        session,
        org_id=org_id,
        project_id=project_id,
        workload_id=resolved,
        destination_id=destination_id,
        event_types=list(event_types),
        ttl_seconds=ttl_seconds,
    )
    headers = _c.idempotency_headers("watch", idempotency_key)
    _c.emit_json(session.client.request("POST", "/api/v1/watches", json=body, headers=headers))


def _inbox_id(ctx: click.Context, param: click.Parameter, value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}", value):
        raise click.BadParameter("expected a single inbox ID", ctx, param)
    return value


@workload.command("watches")
@click.option("--workload-id", help="Only show subscriptions to this workload ID.")
@click.option("--cursor", help="Continue with next_cursor and the same filters.")
@click.option("--limit", type=click.IntRange(1, 20), default=20, show_default=True)
@_c.scope_options()
@click.pass_obj
def list_watches(
    session: CliSession,
    workload_id: str | None,
    cursor: str | None,
    limit: int,
    org_id: str | None,
    project_id: str | None,
) -> None:
    """List your active watches, delivery status and approved destinations."""
    params = _c.scoped_params(
        session, org_id=org_id, project_id=project_id, workload_id=workload_id, cursor=cursor, limit=limit
    )
    _c.emit_json(session.client.request("GET", "/api/v1/watches", params=params))


@workload.command("delivery")
@click.argument("watch_id", callback=_inbox_id)
@click.argument("action", type=click.Choice(["mute", "unmute", "retry"]))
@_c.scope_options()
@click.pass_obj
def set_watch_delivery(
    session: CliSession, watch_id: str, action: str, org_id: str | None, project_id: str | None
) -> None:
    """Pause, resume or retry delivery without affecting the inbox or workload."""
    body = _c.scoped_params(session, org_id=org_id, project_id=project_id, action=action)
    _c.emit_json(session.client.request("POST", f"/api/v1/watches/{watch_id}/delivery", json=body))


@workload.command("alerts")
@click.argument("watch_id", callback=_inbox_id)
@click.option("--cursor", help="Continue with next_cursor or poll later with resume_cursor.")
@click.option("--limit", type=click.IntRange(1, 20), default=20, show_default=True)
@_c.scope_options()
@click.pass_obj
def workload_alerts(
    session: CliSession, watch_id: str, cursor: str | None, limit: int, org_id: str | None, project_id: str | None
) -> None:
    """Read a page of events without acknowledging them."""
    params = _c.scoped_params(
        session, org_id=org_id, project_id=project_id, watch_id=watch_id, cursor=cursor, limit=limit
    )
    _c.emit_json(session.client.request("GET", "/api/v1/alerts", params=params))


@workload.command("ack-alert")
@click.argument("alert_id", callback=_inbox_id)
@_c.scope_options()
@click.pass_obj
def acknowledge_alert(session: CliSession, alert_id: str, org_id: str | None, project_id: str | None) -> None:
    """Acknowledge one alert in your own inbox."""
    params = _c.scoped_params(session, org_id=org_id, project_id=project_id)
    _c.emit_json(session.client.request("POST", f"/api/v1/alerts/{alert_id}/ack", params=params))


@workload.command("unwatch")
@click.argument("watch_id", callback=_inbox_id)
@_c.scope_options()
@click.pass_obj
def unwatch_workload(session: CliSession, watch_id: str, org_id: str | None, project_id: str | None) -> None:
    """Stop a personal watch without stopping the workload."""
    params = _c.scoped_params(session, org_id=org_id, project_id=project_id)
    _c.emit_json(session.client.request("DELETE", f"/api/v1/watches/{watch_id}", params=params))


@workload.command("logs")
@click.argument("workload_id")
@_flag("--follow", "-f", help_text="Keep printing output until the workload stops.")
@click.option("--since", metavar="DURATION", help="Show only output newer than this, spelled 30s, 10m, 2h or 1d.")
@_c.scope_options()
@click.pass_obj
def workload_logs(
    session: CliSession, workload_id: str, follow: bool, since: str | None, org_id: str | None, project_id: str | None
) -> None:
    """Print driver logs for a workload attempt."""

    svc = WorkloadCommandService(session)
    resolved = svc.resolve(workload_id, org_id=org_id, project_id=project_id)
    window: timedelta | None = None
    if since is not None:
        try:
            window = _imp("eyvan.sdk.follow", "parse_duration")(since)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    if not follow and window is None:
        click.echo(session.client.request_text("GET", f"/api/v1/workloads/{resolved}/logs"))
    elif code := svc.follow(resolved, since=window, drain_only=not follow):
        raise SystemExit(code)


def _workload_action_command(action: str) -> click.Command:
    is_kick = action == "kick"
    help_text = (
        "Interrupt this attempt and let WORKLOAD_ID reschedule elsewhere."
        if is_kick
        else f"{action.capitalize()} one workload, or every workload matching --prefix."
    )

    def cb(session: CliSession, **kw: tp.Any) -> None:
        svc = WorkloadCommandService(session)
        wid = kw["workload_id"]
        prefix = kw["prefix"]
        key = kw.get("idempotency_key")
        as_json = kw["as_json"]
        if prefix is not None:
            if wid is not None:
                raise click.UsageError("pass a workload id or --prefix, not both")
            scope = session.workload_scope(org_id=kw["org_id"], project_id=kw["project_id"])
            svc.mutate_prefix(
                prefix, action, scope=scope, confirmed=kw["confirmed"], idempotency_key=key, as_json=as_json
            )
            return
        if wid is None:
            raise click.UsageError("give a workload id, or --prefix to match several")
        svc.mutate(svc.resolve(wid, org_id=kw["org_id"], project_id=kw["project_id"]), action, key, as_json=as_json)

    decs: list[tp.Callable[..., tp.Any]] = [
        click.command(action, help=help_text),
        click.argument("workload_id", required=False),
        _c.scope_options(),
        click.option("--prefix", help="Apply to every workload in this scope whose id or name starts with PREFIX."),
        _flag("--yes", "-y", "confirmed", help_text="Skip confirmation for multiple matches."),
        _c.json_option(None if is_kick else "Emit the workload record as JSON (one array for --prefix)."),
        click.pass_obj,
    ]
    if not is_kick:
        decs.insert(2, _c.idempotency_option())
    return _compose(*decs)(cb)


_c.register_all(workload, *(_workload_action_command(a) for a in (*_WORKLOAD_ACTIONS, "kick")), exec_in_workload)


def register_workload_commands(group: click.Group) -> None:
    """Attach workload commands to the root command group."""

    _c.register_all(group, run_workload, workload)


__all__ = (
    "WorkloadCommandService",
    "register_workload_commands",
    "run_workload",
    "workload",
    "workload_explain",
    "workload_process_status",
    "workload_status",
)
