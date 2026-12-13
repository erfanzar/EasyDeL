# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``eyvan doctor``: preflight the local environment and control plane before submitting."""

from __future__ import annotations

import importlib
import ipaddress
import math
import sys
import typing as tp
from dataclasses import dataclass, field, replace
from enum import Enum
from urllib.parse import urlsplit

import click

from eyvan.sdk.commands.common import JsonRenderer, emit_lines, json_option

if tp.TYPE_CHECKING:
    from eyvan._internal.json_types import JsonValue
    from eyvan.sdk.commands.state import CliSession

DEFAULT_SERVER_BIND_HOST = "127.0.0.1"
SERVER_STARTUP_CHECK = "server-startup-settings"
CALLABLE_TRUST_CHECK = "callable-trust"
_GCP_BACKENDS = frozenset({"gcp", "gcp-tpu", "gcp-attach", "tpu"})
_ACCEL_BACKENDS = frozenset({"gcp-tpu", "gcp-attach", "tpu"})
_LAZY_ATTRS = {
    "newest_source_mtime": ("eyvan.sdk.commands.deployment", "newest_source_mtime"),
    "stale_components": ("eyvan.sdk.commands.deployment", "stale_components"),
}
_IPV4_ENDPOINTS = (
    "https://checkip.amazonaws.com",
    "https://api.ipify.org",
    "https://ifconfig.me/ip",
    "https://ipv4.icanhazip.com",
)


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    if (target := _LAZY_ATTRS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals().setdefault(name, getattr(importlib.import_module(target[0]), target[1]))


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_ATTRS})


def _positive_resource(doc: dict[str, tp.Any], name: str) -> bool:
    v = doc.get(name)
    return not isinstance(v, bool) and isinstance(v, int | float) and v > 0 and math.isfinite(v)


def _norm_backend(pool: dict[str, tp.Any]) -> str:
    return v.strip().lower().replace("_", "-") if isinstance(v := pool.get("capacity_backend"), str) else ""


class CheckStatus(str, Enum):  # noqa: UP042 -- preserve existing Enum string rendering
    """Outcome of one preflight check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One named preflight outcome with an optional actionable remedy."""

    name: str
    status: CheckStatus
    detail: str
    remedy: str = ""

    def as_json(self) -> dict[str, JsonValue]:
        data: dict[str, JsonValue] = {"name": self.name, "status": self.status.value, "detail": self.detail}
        return {**data, "remedy": self.remedy} if self.remedy else data


def _res(name: str, status: str, detail: str, remedy: str = "") -> CheckResult:
    return CheckResult(name, CheckStatus(status), detail, remedy)


def _api_errors() -> tuple[type[Exception], type[Exception]]:
    from eyvan.sdk.client.transport import EyvanUnavailableError
    from eyvan.sdk.commands.http import EyvanApiError

    return EyvanUnavailableError, EyvanApiError


@dataclass
class DoctorReport:
    """Aggregate preflight result."""

    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(c.status in {CheckStatus.FAIL, CheckStatus.SKIP} for c in self.checks)

    @property
    def next_step(self) -> CheckResult | None:
        return next((c for c in self.checks if c.status is not CheckStatus.PASS and c.remedy), None)

    def as_json(self) -> dict[str, JsonValue]:
        from eyvan._internal.client_version import client_version

        step = self.next_step
        doc: dict[str, JsonValue] = {"ok": self.ok, "client_version": client_version()}
        return {**doc, "checks": [c.as_json() for c in self.checks], "next_step": step.as_json() if step else None}


@dataclass(frozen=True, slots=True)
class DoctorCommandService:
    """Run local preflight checks against the configured control plane."""

    session: CliSession
    renderer: JsonRenderer = field(default_factory=JsonRenderer)
    server_bind_host: str = DEFAULT_SERVER_BIND_HOST
    as_json: bool = False
    team: bool = False

    def _load_server_policy(self, *, load_settings_on_loopback: bool = True) -> tuple[tp.Any, tp.Any, str | None, str]:
        from eyvan.server.api import server_bind, server_startup

        try:
            bind = server_bind.ServerBindPolicy.from_host(self.server_bind_host)
        except ValueError as err:
            return None, None, "bind", str(err)
        if bind.is_loopback and not load_settings_on_loopback:
            return bind, None, None, ""
        try:
            return bind, server_startup.server_environment_settings(team=self.team), None, ""
        except ValueError as err:
            return bind, None, "env", str(err)

    def _fetch_lists(
        self,
        check_name: str,
        *paths: str,
        unauthorized: str = "not authorized to read capacity pools",
        bad_shape: str = "control plane returned an unexpected shape",
    ) -> list[list[tp.Any]] | CheckResult:
        unavail_err, api_err = _api_errors()
        try:
            payloads = [self.session.client.request("GET", path) for path in paths]
        except unavail_err as err:
            return _res(check_name, "fail", f"control plane became unreachable: {err}")
        except api_err as err:
            if getattr(err, "status_code", None) in {401, 403}:
                return _res(check_name, "warn", unauthorized)
            raise
        if not all(isinstance(item, list) for item in payloads):
            return _res(check_name, "warn", bad_shape)
        return payloads  # type: ignore[return-value]

    def _pool_dicts(self, check_name: str) -> list[dict[str, tp.Any]] | CheckResult:
        fetched = self._fetch_lists(check_name, "/api/v1/capacity-pools")
        return fetched if isinstance(fetched, CheckResult) else [p for p in fetched[0] if isinstance(p, dict)]

    def _server_startup_check(self) -> CheckResult:
        from eyvan.server.api import server_startup

        name = SERVER_STARTUP_CHECK
        bind, settings, stage, err = self._load_server_policy(load_settings_on_loopback=False)
        if stage == "bind":
            rem = "pass the address the server will bind, as in `eyvan doctor --server-host 0.0.0.0`"
            return _res(name, "fail", f"{self.server_bind_host!r} is not a usable bind address: {err}", rem)
        if bind.is_loopback:
            return _res(name, "pass", f"a server started here on {bind.host} needs no further configuration")
        if stage == "env":
            rem = "correct the setting named above; the server reads the same variables and file"
            return _res(name, "fail", f"the EYVAN_* environment or platform file does not parse: {err}", rem)
        missing = server_startup.unsatisfied_startup_requirements(
            bind, settings, source=server_startup.StartupConfigurationSource.ENVIRONMENT
        )
        if not missing:
            return _res(name, "pass", f"this environment satisfies every requirement of a {bind.host} bind")
        noun = "setting" if len(missing) == 1 else "settings"
        names = ", ".join(r.environment_variable for r in missing)
        msg = (
            f"a server started here on {bind.host} would refuse; "
            f"{len(missing)} {noun} unset or wrong in this environment: {names}"
        )
        return _res(name, "fail", msg, server_startup.format_requirement_bullets(missing))

    def _callable_trust_check(self) -> CheckResult:
        from eyvan.server.api import server_bind, server_startup

        name = CALLABLE_TRUST_CHECK
        bind, settings, stage, _ = self._load_server_policy()
        if stage is not None:
            return _res(
                name,
                "skip",
                "the bind address is not usable" if stage == "bind" else "the EYVAN_* environment does not parse",
            )
        eff = replace(settings, dev_auth_enabled=server_startup.effective_loopback_dev_auth(bind, settings))
        named = ", ".join(settings.trusted_callable_projects)
        if bind.is_loopback and eff.dev_auth_enabled:
            detail = (
                f"loopback development plane trusts callable workloads for: {named} (and default/default)"
                if named
                else "a loopback development plane trusts callable workloads across all projects"
                if server_bind.loopback_unrestricted_callables(bind, eff)
                else "a loopback development plane trusts its own default project"
            )
            return _res(name, "pass", detail)
        if named:
            return _res(name, "pass", f"callable workloads are trusted for: {named}")
        msg = "no project may submit serialized callables, so every @execute submission would be refused with 403"
        rem = (
            "set EYVAN_TRUSTED_CALLABLE_PROJECTS=<org>/<project> on the server, or stand the head up with "
            "`eyvan head up --trust-callable-project <org>/<project>`; command workloads need none of this"
        )
        return _res(name, "warn", msg, rem)

    def _health_check(self) -> tuple[CheckResult, JsonValue | None]:
        _, api_err = _api_errors()
        rem = "start it with `eyvan-server` or check the URL and network path"
        try:
            payload = self.session.client.request("GET", "/api/v1/health")
        except api_err as err:
            return _res("control-plane-reachable", "fail", f"health request failed: {err}", rem), None
        except Exception as err:
            return _res(
                "control-plane-reachable", "fail", f"health request failed: {type(err).__name__}: {err}", rem
            ), None
        return _res("control-plane-reachable", "pass", "health endpoint answered"), payload

    @staticmethod
    def _controller_check(health: JsonValue | None) -> CheckResult:
        if not isinstance(health, dict):
            return _res(
                "controller-mode",
                "fail",
                "health response was not a JSON object",
                "this endpoint is answering but is not an Eyvan control plane",
            )
        mode = health.get("controller")
        if mode == "active":
            return _res("controller-mode", "pass", "controller is reconciling")
        if mode == "api_only":
            return _res(
                "controller-mode",
                "warn",
                "this replica is API-only; workloads and capacity are not reconciled here",
                "another replica must run the controller, or unset EYVAN_CONTROLLER_ENABLED=0",
            )
        return _res(
            "controller-mode",
            "warn",
            f"unrecognized controller mode {mode!r}",
            "this client may be older than the control plane; upgrade it if submissions behave oddly",
        )

    def _fleet_check(self) -> CheckResult:
        unavail_err, api_err = _api_errors()
        name = "submittable-fleet"
        try:
            params = {"org_id": self.session.org_id, "project_id": self.session.project_id}
            payload = self.session.client.request("GET", "/api/v1/fleets", params=params)
        except api_err as err:
            rem = "confirm the token or development identity is accepted by this control plane"
            return _res(name, "fail", f"listing fleets failed: {err}", rem)
        except unavail_err as err:
            rem = "check the URL, network path, and that `eyvan-server` is still running"
            return _res(name, "fail", f"control plane became unreachable while listing fleets: {err}", rem)
        except Exception as err:
            rem = "re-run with a reachable control plane; a preflight that cannot run cannot pass"
            return _res(name, "fail", f"could not list fleets: {type(err).__name__}: {err}", rem)
        if not (names := _fleet_names(payload)):
            rem = (
                "eyvan autoscale init      # once: project, fleet prefix, egress\n"
                "eyvan up --region REGION  # discover spot quota, generate, apply\n"
                "eyvan up FLEET.yaml       # or apply a fleet you wrote"
            )
            return _res(name, "fail", "no fleet is applied on this control plane", rem)
        if (active := self.session.active_context) is not None and active.fleet in names:
            return _res(name, "pass", f"active fleet {active.fleet!r}")
        if len(names) == 1:
            return _res(name, "pass", f"only fleet {names[0]!r} will be used")
        rem = "select one with `eyvan use FLEET`, or submit explicitly as FLEET/NODE_TYPE"
        return _res(name, "warn", f"{len(names)} fleets are applied and none is selected: {', '.join(names)}", rem)

    def _budget_pricing_check(self) -> CheckResult:
        unavail_err, api_err = _api_errors()
        name = "budget-pricing"
        try:
            budgets = self.session.client.request("GET", "/api/v1/budgets", params={"org_id": self.session.org_id})
            pools = self.session.client.request("GET", "/api/v1/capacity-pools")
        except unavail_err as err:
            return _res(name, "fail", f"control plane became unreachable: {err}")
        except api_err as err:
            if getattr(err, "status_code", None) in {401, 403}:
                return _res(
                    name, "warn", "not authorized to read budgets, so budget/pricing consistency was not checked"
                )
            return _res(name, "fail", f"could not read budgets or pools: {err}")
        except Exception as err:
            return _res(name, "fail", f"could not read budgets or pools: {type(err).__name__}: {err}")
        hard = any(
            isinstance(b, dict) and b.get("hard_limit") and b.get("limit")
            for b in (budgets if isinstance(budgets, list) else ())
        )
        if not hard:
            return _res(name, "pass", "no hard money budget is configured")
        if not (unpriced := sorted(_unpriced_pool_names(pools))):
            return _res(name, "pass", "every enabled pool prices its resources")
        msg = f"a hard money budget is set but {len(unpriced)} pool(s) declare no unit prices: {', '.join(unpriced[:5])}"
        return _res(
            name, "fail", msg, "set unit_prices on those pools; unpriced capacity costs zero, so the budget cannot bind"
        )

    def _price_drift_check(self) -> CheckResult:
        name = "price-drift"
        fetched = self._fetch_lists(
            name,
            "/api/v1/capacity-pools",
            "/api/v1/cells",
            unauthorized="not authorized to read capacity, so prices were not compared",
            bad_shape="control plane returned an unexpected capacity shape",
        )
        if isinstance(fetched, CheckResult):
            return fetched
        from pydantic import ValidationError

        from eyvan.records import CapacityPoolRecord, CellRecord, CellState
        from eyvan.server.service.pricing_resolver import audit_price_drift

        try:
            pool_recs = [CapacityPoolRecord.model_validate(p) for p in fetched[0]]
            cell_recs = [CellRecord.model_validate(c) for c in fetched[1]]
        except ValidationError as err:
            return _res(name, "warn", f"could not parse capacity records: {err}")
        if not (drift := audit_price_drift(pools=pool_recs, cells=cell_recs)):
            live = [c for c in cell_recs if c.state is not CellState.DELETED]
            if live and all(not c.unit_prices for c in live):
                msg = f"no cell carries a price, so cost reporting is structurally zero across {len(live)} cell(s)"
                rem = (
                    "add `unit_prices` to the pool in your fleet config; "
                    "`eyvan capacity billing` cannot distinguish a free fleet from an unpriced one"
                )
                return _res(name, "warn", msg, rem)
            return _res(name, "pass", "every priced cell agrees with its pool")
        w = max(drift, key=lambda f: abs(f.relative_delta))
        msg = (
            f"{len(drift)} cell(s) declare a price their pool does not; "
            f"worst is {w.record_id} at {w.observed_hourly_unit} vs {w.expected_hourly_unit} from {w.expected_source}"
        )
        return _res(
            name, "warn", msg, "re-apply the fleet config, or price the pool deliberately if the difference is intended"
        )

    def _unschedulable_pool_check(self) -> CheckResult:
        name = "pool-schedulability"
        if isinstance(pools := self._pool_dicts(name), CheckResult):
            return pools

        def _has_accel(p: dict[str, tp.Any]) -> bool:
            a = p.get("accelerator_type")
            if (isinstance(a, str) and a.strip().lower() not in {"", "cpu"}) or _norm_backend(p) in _ACCEL_BACKENDS:
                return True
            return any(
                isinstance(res := p.get(k), dict) and any(_positive_resource(res, r) for r in ("gpu", "tpu"))
                for k in ("capacity", "allocatable")
            )

        bad = sorted(
            (str(p.get("id")), tuple(inv))
            for p in pools
            if p.get("enabled") is True
            and _has_accel(p)
            and (
                inv := [
                    f"{k}.{r}"
                    for k in ("capacity", "allocatable")
                    for r in ("cpu", "memory_gib")
                    if not isinstance(res := p.get(k), dict) or not _positive_resource(res, r)
                ]
            )
        )
        if not bad:
            return _res(name, "pass", "every enabled accelerator pool advertises positive CPU and memory")
        examples = ", ".join(f"{pid} ({', '.join(fields)})" for pid, fields in bad[:3])
        rem = (
            "Edit the fleet YAML first: remove explicit zero `resources.cpu`, `resources.memory_gib`, "
            "`allocatable.cpu`, or `allocatable.memory_gib` overrides for cataloged shapes, or replace them "
            "with positive host values; unknown shapes require complete manual resource and allocatable vectors. "
            "Then run `eyvan up <fleet.yaml>`. If this is a quota-generated cached fleet, run "
            "`eyvan autoscale generate` before `eyvan up`, or rerun `eyvan up --quota-based --preemptible`, "
            "so the quota/catalog cache is regenerated."
        )
        return _res(
            name, "warn", f"{len(bad)} enabled accelerator pool(s) have non-positive host CPU or memory: {examples}", rem
        )

    def _kueue_check(self) -> CheckResult:
        name = "kueue-preconditions"
        if isinstance(pools := self._pool_dicts(name), CheckResult):
            return pools
        queues = sorted(
            {
                q
                for p in pools
                if isinstance(opts := p.get("provider_options", {}), dict)
                and (q := str(opts.get("queue_name", "")).strip())
            }
        )
        if not queues:
            return _res(name, "pass", "no capacity pool routes through kueue, so no ClusterQueue can evict Eyvan's work")
        msg = (
            f"{len(queues)} pool queue(s) configured ({', '.join(queues[:3])}); "
            "cluster-side preemption was not verified from here"
        )
        rem = (
            "run this check from inside the cluster, or confirm preemption.withinClusterQueue and "
            "reclaimWithinCohort are both 'Never' on each ClusterQueue Eyvan uses"
        )
        return _res(name, "warn", msg, rem)

    def _native_worker_route_check(self) -> CheckResult:
        name = "native-worker-route"
        if isinstance(pools := self._pool_dicts(name), CheckResult):
            return pools
        native = [p for p in pools if str(p.get("executor", "")) == "eyvan-native" and p.get("enabled")]
        if not native:
            return _res(name, "pass", "no enabled pool uses the eyvan-native executor, so no worker route is required")
        if (obs := self._observed_public_ipv4()) is None:
            msg = f"{len(native)} eyvan-native pool(s) enabled; this machine's public IPv4 could not be determined"
            rem = "a public-routed fleet pins its ingress rule to this address; verify it by hand before submitting"
            return _res(name, "warn", msg, rem)
        rem = (
            f"if a cell stalls in EXECUTION_CONNECTING, confirm the ingress rule still allows {obs}/32 "
            "on the native worker port -- it is pinned to this address and does not follow a network change"
        )
        return _res(name, "pass", f"{len(native)} eyvan-native pool(s) enabled; this machine is {obs}", rem)

    @staticmethod
    def _observed_public_ipv4() -> str | None:
        import httpx

        timeout = httpx.Timeout(5.0, connect=3.0)
        for endpoint in _IPV4_ENDPOINTS:
            try:
                with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
                    resp = client.get(endpoint)
                    resp.raise_for_status()
                if (addr := ipaddress.ip_address(resp.text.strip())).version == 4:
                    return str(addr)
            except (httpx.HTTPError, OSError, ValueError):
                continue
        return None

    def _source_drift_check(self) -> CheckResult:
        from eyvan.sdk.commands import doctor_preflights as pf

        if _attr("newest_source_mtime")() is None:
            return _res("source-drift", "pass", "installed package, not a source checkout")
        profile = pf.serving_or_default_runtime_profile(self.session.base_url)
        if not (stale := _attr("stale_components")(runtime_profile_path=profile)):
            return _res("source-drift", "pass", "every local component is newer than the source")
        msg = f"running older code than the source tree: {', '.join(stale)}"
        return _res("source-drift", "warn", msg, "eyvan runtime deploy --yes")

    def _local_preflight_checks(self) -> tuple[CheckResult, ...]:
        from eyvan.config import EyvanSettings
        from eyvan.sdk.commands import doctor_preflights as pf

        url = self.session.base_url
        try:
            settings = EyvanSettings.from_env()
        except ValueError as err:
            return (_res("local-preflight", "skip", f"the EYVAN_* environment does not parse: {err}"),)
        fns = (
            pf.check_gcloud_authentication(),
            pf.check_secret_manager_bind(),
            pf.check_artifact_store(settings, url),
            pf.check_runtime_profile(url),
            pf.check_control_plane_port(url),
        )
        return tuple(_res(*o) for o in fns)

    def _reconcile_local_gcloud_checks(self, report: DoctorReport) -> None:
        from eyvan.config import EyvanSettings
        from eyvan.sdk.commands import doctor_preflights as pf

        url = self.session.base_url
        host = (urlsplit(url).hostname or "").strip().lower() if url else ""
        try:
            is_local = host == "localhost" or (bool(host) and ipaddress.ip_address(host).is_loopback)
        except ValueError:
            is_local = False
        if not is_local or pf.serving_or_default_runtime_profile(url).expanduser().exists():
            return
        try:
            if pf.effective_artifact_store_uri(EyvanSettings.from_env(), url).startswith("gs://"):
                return
            pools = self.session.client.request("GET", "/api/v1/capacity-pools")
        except Exception:
            return
        enabled = [
            p
            for p in (pools if isinstance(pools, list) else ())
            if isinstance(p, dict) and p.get("enabled") is not False
        ]
        if not enabled or any(
            (isinstance(pr := p.get("provider"), str) and pr.strip().lower().startswith("gcp"))
            or (_norm_backend(p) in _GCP_BACKENDS)
            for p in enabled
        ):
            return
        detail = "not applicable: this loopback plane runs only local pools and has no GCP runtime profile"
        gcloud_checks = {"gcloud-authentication", "secret-manager-bind-permission"}
        report.checks = [
            _res(c.name, "pass", detail) if c.name in gcloud_checks and c.status is not CheckStatus.PASS else c
            for c in report.checks
        ]

    def report(self) -> DoctorReport:
        """Run every check in dependency order and collect the outcomes."""
        from eyvan.sdk.commands.doctor_binaries import check_data_plane_binaries

        url = self.session.base_url
        org = self.session.org_id
        proj = self.session.project_id
        ep_rem = "pass --url, set EYVAN_URL, or select a context with `eyvan use FLEET`"
        endpoint = (
            _res("control-plane-url", "pass", url)
            if url
            else _res("control-plane-url", "fail", "no control-plane URL is configured", ep_rem)
        )
        report = DoctorReport(
            checks=[
                self._server_startup_check(),
                self._callable_trust_check(),
                *self._local_preflight_checks(),
                *(_res(*o) for o in check_data_plane_binaries()),
                endpoint,
            ]
        )
        if endpoint.status is CheckStatus.FAIL:
            return report
        health_check, health = self._health_check()
        report.checks.append(health_check)
        if health_check.status is CheckStatus.FAIL:
            report.checks.extend(
                _res(nm, "skip", "control plane is unreachable") for nm in ("identity-scope", "submittable-fleet")
            )
            return report
        self._reconcile_local_gcloud_checks(report)
        id_msg = "no organization/project scope is configured; the server default will be used"
        id_rem = "set --org/--project, or save one with `eyvan use FLEET --org ORG --project PROJECT`"
        identity = (
            _res("identity-scope", "pass", f"{org}/{proj}")
            if org and proj
            else _res("identity-scope", "warn", id_msg, id_rem)
        )
        post_names = "fleet budget_pricing price_drift unschedulable_pool kueue native_worker_route source_drift".split()
        report.checks.extend(
            (self._controller_check(health), identity, *(getattr(self, f"_{n}_check")() for n in post_names))
        )
        return report

    def run(self) -> None:
        """Emit the report and exit non-zero when any check failed or skipped."""
        report = self.report()
        if self.as_json:
            self.renderer.emit(report.as_json())
        else:
            emit_lines(self.render(report))
        if not report.ok:
            raise SystemExit(1)

    @staticmethod
    def render(report: DoctorReport) -> tuple[str, ...]:
        """Render one report as human-readable terminal lines."""
        lines: list[str] = []
        if (step := report.next_step) is not None:
            lines.extend((f"  next: {step.detail}", *(f"        {ln}" for ln in step.remedy.splitlines()), ""))
        for chk in report.checks:
            lines.append(f"  {chk.status.value.upper():5} {chk.name}  {chk.detail}")
            lines.extend(
                f"{'        -> ' if i == 0 else '           '}{ln}" for i, ln in enumerate(chk.remedy.splitlines())
            )
        counts = [
            (sum(c.status is st for c in report.checks), lbl)
            for st, lbl in ((CheckStatus.FAIL, "failed"), (CheckStatus.WARN, "warned"))
        ]
        summary = [f"{len(report.checks)} checks", *(f"{n} {lbl}" for n, lbl in counts if n)]
        lines.extend(("", f"  {', '.join(summary) if len(summary) > 1 else summary[0] + ', all passing'}"))
        return tuple(lines)


def _unpriced_pool_names(payload: JsonValue) -> set[str]:
    unpriced: set[str] = set()
    for pool in payload if isinstance(payload, list) else ():
        if (
            not isinstance(pool, dict)
            or pool.get("enabled") is False
            or not isinstance(res := pool.get("capacity"), dict)
        ):
            continue
        prices = pool.get("unit_prices")
        priced = (
            {k for k, v in prices.items() if isinstance(v, int | float) and v} if isinstance(prices, dict) else set()
        )
        if {k for k, v in res.items() if k != "custom" and isinstance(v, int | float) and v} - priced:
            name = pool.get("id") or pool.get("node_type")
            unpriced.add(name if isinstance(name, str) else "<unnamed pool>")
    return unpriced


def _fleet_names(payload: JsonValue) -> tuple[str, ...]:
    raw = (
        e if isinstance(e, str) else (e.get("name") or e.get("fleet") if isinstance(e, dict) else None)
        for e in (payload if isinstance(payload, list) else ())
    )
    return tuple(dict.fromkeys(n for n in raw if isinstance(n, str) and n))


@click.command("doctor")
@click.option(
    "--server-host",
    default=DEFAULT_SERVER_BIND_HOST,
    show_default=True,
    help="Bind address to preflight a server for; the same value `eyvan-server --host` takes.",
)
@click.option(
    "--team",
    is_flag=True,
    help="Preflight a server started with `eyvan-server --team` (the platform file's `team: true` is read anyway).",
)
@json_option()
@click.pass_obj
def doctor(session: CliSession, server_host: str, team: bool, as_json: bool) -> None:
    """Check credentials, connectivity, and fleet readiness before submitting."""
    DoctorCommandService(session, server_bind_host=server_host, as_json=as_json, team=team).run()


def register_doctor_commands(group: click.Group) -> None:
    """Attach the doctor command to the root command group."""
    group.add_command(doctor)


__all__ = (
    "CALLABLE_TRUST_CHECK",
    "DEFAULT_SERVER_BIND_HOST",
    "SERVER_STARTUP_CHECK",
    "CheckResult",
    "CheckStatus",
    "DoctorCommandService",
    "DoctorReport",
    "doctor",
    "register_doctor_commands",
)
