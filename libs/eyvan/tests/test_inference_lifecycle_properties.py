# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Hypothesis property-based tests for Eyvan managed inference & public ingress invariants.

Exercises the exact failure modes and adjacent patterns uncovered during live
Spot TPU serving incidents:

1. Multi-port managed GCP ingress batching, IP-rotation self-healing, and
   zero-leak firewall rule cleanup on last-cell release.
2. Cross-cell and cross-generation replica state isolation, IP convergence,
   ABA fencing on interruption notices and in-flight telemetry scrapes, and
   non-orphaning of surge replacements.
3. Three-valued probe semantics (healthy vs definite unhealthy vs unreachable)
   preventing fleet-wide deletion on ISP IP rotation or network blips.
4. Lifecycle drain-policy monotonicity, honest reason formatting, and surge
   budget bounds.
5. Telemetry readiness parsing safety and single-source-of-truth
   ``hot_standby_replicas`` autoscaling bounds without scale-to-zero oscillation.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from eyvan._internal.json_types import JsonObject
from eyvan.capacity.drivers.base import CapacityStatus, MutationContext
from eyvan.capacity.drivers.gcp import GcpCapacityDriver
from eyvan.capacity.fleet_state import FleetStateStore, LocalBackend
from eyvan.capacity.providers.gcp import ProviderObservation
from eyvan.capacity.providers.gcp.native_worker_ingress import (
    GcloudNativeWorkerPublicIngress,
    PublicIpv4ResolutionError,
    list_managed_ingress_rules,
    release_managed_ingress_rule,
)
from eyvan.config import EyvanSettings
from eyvan.domain.inference_autoscale import (
    AutoscaleActionKind,
    AutoscalePolicyConfig,
    AutoscaleReplicaLoad,
    plan_inference_autoscale,
)
from eyvan.domain.inference_policy import (
    DrainPolicyConfig,
    InterruptionSignal,
    ReplicaLifecycleSnapshot,
    ReplicaLifecycleState,
    _compute_drain_deadline,
    _effective_notice_seconds,
    plan_replica_lifecycle_actions,
)
from eyvan.domain.inference_telemetry import (
    ReplicaTelemetrySample,
    parse_replica_telemetry,
)
from eyvan.identity.inference_keys import InferenceKeySealer
from eyvan.records import (
    CapacityClass,
    CellRecord,
    CellState,
    HostInterruptionNotice,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDeploymentRecord,
    InferenceDrainPolicy,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InterruptionKind,
    InterruptionSource,
    LeaseRecord,
    LeaseState,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    ResourceVector,
    Role,
    RoleGrant,
    WorkloadState,
)
from eyvan.server.controller import EyvanController, InferenceTelemetryScrapeResult
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.control_plane import ControlPlaneService

pytestmark = pytest.mark.fast

T0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
_TAG = "eyvan-nw-0123456789abcdef01234567"
_INEQUALITY_RE = re.compile(r"(\d+)s\s+remaining\s*<\s*(\d+)s")


@dataclass(slots=True)
class _FirewallRunner:
    """In-memory strict gcloud firewall-rule surface for property tests."""

    rules: dict[str, JsonObject] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def __call__(self, args: tuple[str, ...] | list[str]) -> subprocess.CompletedProcess[str]:
        command = tuple(args)
        self.calls.append(command)
        operation = command[2]
        if operation == "list":
            return subprocess.CompletedProcess(["gcloud"], 0, json.dumps(list(self.rules.values())), "")
        rule_name = command[3]
        if operation == "delete":
            if rule_name not in self.rules:
                return subprocess.CompletedProcess(["gcloud"], 1, "", "NOT_FOUND")
            del self.rules[rule_name]
            return subprocess.CompletedProcess(["gcloud"], 0, "", "")
        if operation == "describe":
            rule = self.rules.get(rule_name)
            if rule is None:
                return subprocess.CompletedProcess(["gcloud"], 1, "", "NOT_FOUND")
            return subprocess.CompletedProcess(["gcloud"], 0, json.dumps(rule), "")
        if operation == "create":
            self.rules[rule_name] = self._rule_from_create(command)
            return subprocess.CompletedProcess(["gcloud"], 0, "", "")
        if operation == "update":
            self.rules[rule_name] = self._rule_from_update(command, self.rules[rule_name])
            return subprocess.CompletedProcess(["gcloud"], 0, "", "")
        raise AssertionError(f"unexpected gcloud firewall operation {operation!r}")

    @staticmethod
    def _value(args: tuple[str, ...], flag: str) -> str:
        if flag in args:
            return args[args.index(flag) + 1]
        prefix = f"{flag}="
        for value in args:
            if value.startswith(prefix):
                return value.removeprefix(prefix)
        raise AssertionError(f"missing flag {flag!r}")

    @classmethod
    def _rule_from_create(cls, args: tuple[str, ...]) -> JsonObject:
        project = cls._value(args, "--project")
        network = cls._value(args, "--network")
        return {
            "name": args[3],
            "description": cls._value(args, "--description"),
            "direction": "INGRESS",
            "network": f"https://www.googleapis.com/compute/v1/projects/{project}/global/networks/{network}",
            "priority": int(cls._value(args, "--priority")),
            "targetTags": [cls._value(args, "--target-tags")],
            "allowed": [{"IPProtocol": "tcp", "ports": [cls._value(args, "--allow").split(":", 1)[1]]}],
            "sourceRanges": [cls._value(args, "--source-ranges")],
            "disabled": False,
        }

    @classmethod
    def _rule_from_update(cls, args: tuple[str, ...], existing: JsonObject) -> JsonObject:
        updated = dict(existing)
        updated["description"] = cls._value(args, "--description")
        updated["priority"] = int(cls._value(args, "--priority"))
        updated["targetTags"] = [cls._value(args, "--target-tags")]
        updated["allowed"] = [{"IPProtocol": "tcp", "ports": [cls._value(args, "--allow").split(":", 1)[1]]}]
        updated["sourceRanges"] = [cls._value(args, "--source-ranges")]
        updated["disabled"] = False
        return updated


class _CountingIpv4Resolver:
    def __init__(self, address: ipaddress.IPv4Address) -> None:
        self.address = address
        self.calls = 0
        self.fail = False

    def resolve(self) -> ipaddress.IPv4Address:
        self.calls += 1
        if self.fail:
            raise PublicIpv4ResolutionError("simulated local public IPv4 outage")
        return self.address


class _NoopSecrets:
    def ensure(self, *, project: str, management_uid: str, value: str, reader_service_account: str) -> str:
        return f"projects/{project}/secrets/eyvan-native-{management_uid}/versions/latest"

    def delete(self, *, project: str, management_uid: str) -> None:
        return None


class _MemoryProvider:
    def ensure(self, record: object) -> ProviderObservation:
        del record
        return ProviderObservation(CapacityStatus.HEALTHY, "ready")

    def delete(self, resource_id: str, *, project: str, zone: str, management_uid: str | None = None) -> None:
        del resource_id, project, zone, management_uid


@dataclass
class _RecordingAgent:
    synced: list[tuple[str, tuple[int, ...]]]

    def ensure_cell_ingress_ports(self, cell_id: str, ports: tuple[int, ...]) -> None:
        self.synced.append((cell_id, tuple(ports)))


class _ScriptedScraper:
    def __init__(self) -> None:
        self.results: dict[str, InferenceTelemetryScrapeResult] = {}

    async def __call__(
        self,
        *,
        deployment: InferenceDeploymentRecord,
        replica: InferenceReplicaRecord,
        api_key: str | None,
        timeout_s: float,
    ) -> InferenceTelemetryScrapeResult:
        del deployment, api_key, timeout_s
        return self.results.get(
            replica.replica_id,
            InferenceTelemetryScrapeResult(
                ok=True,
                sample=ReplicaTelemetrySample(running_requests=0, waiting_requests=0, ready=True),
            ),
        )


def _public_ipv4s() -> st.SearchStrategy[ipaddress.IPv4Address]:
    # Pure RFC 5737 documentation IPv4 blocks (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24).
    return st.tuples(
        st.sampled_from(["192.0.2", "198.51.100", "203.0.113"]),
        st.integers(min_value=1, max_value=254),
    ).map(lambda parts: ipaddress.IPv4Address(f"{parts[0]}.{parts[1]}"))


# ---------------------------------------------------------------------------
# Property 1: Multi-port managed ingress, IP rotation, and zero-leak release
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    worker_port=st.integers(min_value=8100, max_value=8199),
    extra_ports=st.lists(st.integers(min_value=8000, max_value=8099), min_size=1, max_size=4, unique=True),
    ip_rotations=st.lists(_public_ipv4s(), min_size=2, max_size=4),
    cell_kind=st.sampled_from(["tpu", "compute"]),
    has_sibling=st.booleans(),
    network=st.sampled_from([None, "default", "research-vpc"]),
)
def test_property_multi_port_public_ingress_rotation_and_zero_leak_release(
    monkeypatch: pytest.MonkeyPatch,
    worker_port: int,
    extra_ports: list[int],
    ip_rotations: list[ipaddress.IPv4Address],
    cell_kind: str,
    has_sibling: bool,
    network: str | None,
) -> None:
    import eyvan.capacity.providers.gcp.native_worker_ingress as ingress_module

    runner = _FirewallRunner()
    # Keep a foreign rule on the same project/VPC to prove we NEVER touch unmanaged rules.
    runner.rules["foreign-ssh"] = {
        "name": "foreign-ssh",
        "description": "unmanaged operator ssh rule",
        "direction": "INGRESS",
        "network": f"https://www.googleapis.com/compute/v1/projects/project-a/global/networks/{network or 'default'}",
        "priority": 1000,
        "targetTags": ["ssh"],
        "allowed": [{"IPProtocol": "tcp", "ports": ["22"]}],
        "sourceRanges": ["198.51.100.1/32"],
        "disabled": False,
    }
    monkeypatch.setattr(
        ingress_module,
        "list_managed_ingress_rules",
        lambda *, project: list_managed_ingress_rules(project=project, runner=runner),
    )
    monkeypatch.setattr(
        ingress_module,
        "release_managed_ingress_rule",
        lambda *, project, rule_name: release_managed_ingress_rule(project=project, rule_name=rule_name, runner=runner),
    )

    resolver = _CountingIpv4Resolver(ip_rotations[0])
    ingress = GcloudNativeWorkerPublicIngress(
        network_tag=_TAG,
        public_ipv4_resolver=resolver,
        runner=runner,
    )

    with tempfile.TemporaryDirectory() as tmp:
        state = FleetStateStore(LocalBackend(Path(tmp) / "fleet.json"))
        provider = _MemoryProvider()
        router = GcpCapacityDriver(
            state,
            tpu_provider=provider,
            compute_provider=provider,
            execution_backend="eyvan-native",
            native_worker_port=worker_port,
            native_worker_package="gs://artifacts/eyvan/eyvan.whl",
            native_worker_package_sha256="a" * 64,
            native_worker_shared_secret="test-secret-root",
            native_worker_secrets=_NoopSecrets(),
            native_worker_public_ingress=ingress,
        )

        def _spec(kind: str) -> dict[str, object]:
            opts: dict[str, object] = {
                "bootstrap_egress": "public-internet",
                "service_account": "worker@project-a.iam.gserviceaccount.com",
            }
            if network is not None:
                opts["network"] = network
            if kind == "compute":
                opts["machine_type"] = "c4-standard-8"
            return {
                "project": "project-a",
                "zone": "us-central2-b",
                "capacity_backend": f"gcp-{kind}",
                "accelerator_type": "v6e-8" if kind == "tpu" else "c4-standard-8",
                "capacity_class": "spot",
                "executor": "eyvan-native",
                "provider_options": opts,
            }

        router.apply_capacity("primary", _spec(cell_kind), MutationContext("create-1", 1, "tok-1"))
        if has_sibling:
            sibling_kind = "compute" if cell_kind == "tpu" else "tpu"
            router.apply_capacity("sibling", _spec(sibling_kind), MutationContext("create-2", 1, "tok-2"))

        # Persist & open all exposed workload/inference ports in ONE single IPv4 lookup batch.
        calls_before = resolver.calls
        ensured = router.ensure_cell_public_ingress_ports("primary", extra_ports)
        assert ensured == tuple(sorted(extra_ports))
        assert resolver.calls == calls_before + 1

        expected_ports = {worker_port, *extra_ports}

        # Every ISP IP rotation must update EVERY managed port rule in ONE IPv4 lookup per reconcile.
        for idx, new_ip in enumerate(ip_rotations[1:], start=2):
            resolver.address = new_ip
            calls_before = resolver.calls
            router.reconcile("primary", MutationContext(f"rec-{idx}", 1, "tok-1"))
            assert resolver.calls == calls_before + 1

            managed = list_managed_ingress_rules(project="project-a", runner=runner)
            assert {r.port for r in managed} == expected_ports
            assert all(r.source_range == f"{new_ip}/32" for r in managed)
            assert all(r.network_tag == _TAG for r in managed)

        # Transient IPv4 discovery failure must keep all existing managed rules instead of failing reconcile.
        resolver.fail = True
        router.reconcile("primary", MutationContext("rec-offline", 1, "tok-1"))
        # Introducing a brand-new port while IPv4 discovery is down must fail closed.
        new_port = 9999
        with pytest.raises(PublicIpv4ResolutionError):
            ingress.ensure_ports(project="project-a", network=network, ports=(worker_port, new_port))
        resolver.fail = False

        # Releasing primary while sibling remains must keep ALL managed port rules alive.
        router.release("primary", MutationContext("rel-1", 2, "tok-2"))
        remaining_managed = list_managed_ingress_rules(project="project-a", runner=runner)
        if has_sibling:
            assert {r.port for r in remaining_managed} == expected_ports
            router.release("sibling", MutationContext("rel-2", 2, "tok-2"))
            remaining_managed = list_managed_ingress_rules(project="project-a", runner=runner)

        # Once the last native cell on the VPC is gone, EVERY managed port rule is swept and foreign rules survive.
        assert remaining_managed == ()
        assert "foreign-ssh" in runner.rules


# ---------------------------------------------------------------------------
# Property 2: Cross-cell / cross-generation replica isolation & ABA fencing
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    ip_a=_public_ipv4s(),
    ip_b=_public_ipv4s(),
    ip_b_rotated=_public_ipv4s(),
    notice_kind=st.sampled_from([InterruptionKind.SPOT_PREEMPTION, InterruptionKind.SCHEDULED_MAINTENANCE]),
    notice_window_s=st.integers(min_value=0, max_value=600),
    go_through_unleased=st.booleans(),
    pre_spawn_surge=st.booleans(),
)
def test_property_replica_rebind_clears_stale_state_and_fences_late_callbacks(
    ip_a: ipaddress.IPv4Address,
    ip_b: ipaddress.IPv4Address,
    ip_b_rotated: ipaddress.IPv4Address,
    notice_kind: InterruptionKind,
    notice_window_s: int,
    go_through_unleased: bool,
    pre_spawn_surge: bool,
) -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        sealer = InferenceKeySealer(b"prop-rebind-test-secret-0000001")
        service = ControlPlaneService(repo, inference_sealer=sealer)
        scraper = _ScriptedScraper()
        invalidated: list[tuple[str, str]] = []
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(),
            inference_scraper=scraper,
            on_inference_replica_draining=lambda dep_id, rep_id: invalidated.append((dep_id, rep_id)),
        )
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-p", owner="admin", created_by="admin"))
            await tx.put_project(ProjectRecord(org_id="org-p", id="proj-p", owner="admin", created_by="admin"))
        owner = Principal(
            subject="alice",
            grants=(RoleGrant(role=Role.PROJECT_SUBMITTER, org_id="org-p", project_id="proj-p"),),
        )
        dep, _, _ = await service.create_inference_deployment(
            owner,
            org_id="org-p",
            project_id="proj-p",
            slug="prop-rebind",
            name="Prop Rebind",
            engine_spec=InferenceEngineSpec(engine=InferenceEngineKind.ESURGE, model="Qwen/Test", port=8001),
            capacity_policy=InferenceCapacityPolicy(shape="v6e-8", zones=("us-central2-b",)),
            autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=1, max_replicas=4),
            drain_policy=InferenceDrainPolicy(min_overlap_notice_s=60, max_surge_replicas=2),
            idempotency_key="prop-rebind-create",
        )
        await controller.reconcile_inference_replicas_once(now=T0)
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
            wl = await tx.get_workload(rep.replica_id)
            assert wl is not None
            cell_a = CellRecord(
                id="cell-a",
                provider="gcp-tpu",
                provider_project="demo",
                region="us-central2",
                zone="us-central2-b",
                accelerator_type="v6e-8",
                capacity_class=CapacityClass.SPOT,
                capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                endpoint="http://127.0.0.1:8090",
                state=CellState.READY,
            )
            cell_b = cell_a.model_copy(update={"id": "cell-b"})
            await tx.put_cell(cell_a)
            await tx.put_cell(cell_b)
            lease_a = LeaseRecord(
                id="lease-a",
                workload_id=wl.id,
                cell_id=cell_a.id,
                org_id=wl.org_id,
                project_id=wl.project_id,
                state=LeaseState.ACTIVE,
                resources=wl.spec.gang,
                fencing_token="fence-a",
                expires_at=T0 + timedelta(hours=1),
            )
            await tx.put_lease(lease_a)
            await tx.put_workload(
                wl.model_copy(
                    update={
                        "state": WorkloadState.RUNNING,
                        "generation": 1,
                        "lease_id": lease_a.id,
                        "lease_ids": (lease_a.id,),
                        "service_endpoint": None,
                    }
                )
            )

        controller._cell_head_ips["cell-a"] = str(ip_a)
        controller._cell_head_ips["cell-b"] = str(ip_b)
        await controller.observe_inference_interruptions_once(now=T0)
        await controller.scrape_inference_telemetry_once(now=T0)

        # Cell A suffers an interruption notice (and optionally spawns a surge replacement in PREEMPTION_WARN).
        controller._cell_interruption_notices["cell-a"] = {
            "kind": notice_kind.value,
            "source": InterruptionSource.PROVIDER_POLL.value,
            "notice_window_s": max(120, notice_window_s) if pre_spawn_surge else notice_window_s,
            "detail": "cell-a unhealthy",
        }
        await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=2))
        if pre_spawn_surge:
            await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=2))

        async with repo.transaction() as tx:
            rep_on_a = await tx.get_inference_replica(rep.replica_id)
            assert rep_on_a is not None
            assert rep_on_a.interruption_notice is not None
            old_endpoint = rep_on_a.endpoint_url
            assert old_endpoint == f"http://{ip_a}:8001"

        # Optionally pass through an unleased PENDING state first: must NOT inherit cell-a's notice!
        if go_through_unleased:
            async with repo.transaction() as tx:
                wl_cur = await tx.get_workload(rep.replica_id)
                assert wl_cur is not None
                await tx.put_workload(
                    wl_cur.model_copy(
                        update={
                            "state": WorkloadState.PENDING,
                            "generation": 2,
                            "lease_id": None,
                            "lease_ids": (),
                            "service_endpoint": None,
                        }
                    )
                )
            await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=4))
            async with repo.transaction() as tx:
                rep_queued = await tx.get_inference_replica(rep.replica_id)
            assert rep_queued is not None
            assert rep_queued.cell_id is None
            assert rep_queued.endpoint_url is None
            assert rep_queued.interruption_notice is None
            assert rep_queued.state is InferenceReplicaState.PROVISIONING
            assert rep_queued.workload_generation == 2

        # Rebind workload onto healthy cell-b at a new generation!
        new_gen = 3 if go_through_unleased else 2
        async with repo.transaction() as tx:
            wl_cur = await tx.get_workload(rep.replica_id)
            assert wl_cur is not None
            lease_b = LeaseRecord(
                id="lease-b",
                workload_id=wl_cur.id,
                cell_id="cell-b",
                org_id=wl_cur.org_id,
                project_id=wl_cur.project_id,
                state=LeaseState.ACTIVE,
                resources=wl_cur.spec.gang,
                fencing_token="fence-b",
                expires_at=T0 + timedelta(hours=1),
            )
            await tx.put_lease(lease_b)
            await tx.put_workload(
                wl_cur.model_copy(
                    update={
                        "state": WorkloadState.RUNNING,
                        "generation": new_gen,
                        "lease_id": lease_b.id,
                        "lease_ids": (lease_b.id,),
                        "service_endpoint": None,
                    }
                )
            )

        await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=6))
        async with repo.transaction() as tx:
            rep_on_b = await tx.get_inference_replica(rep.replica_id)
        assert rep_on_b is not None
        assert rep_on_b.cell_id == "cell-b"
        assert rep_on_b.workload_generation == new_gen
        assert rep_on_b.endpoint_url == f"http://{ip_b}:8001"
        assert rep_on_b.metrics_url == f"http://{ip_b}:8001/metrics"
        assert rep_on_b.interruption_notice is None
        assert rep_on_b.state is InferenceReplicaState.WARMING
        assert rep_on_b.ready_at is None
        assert (dep.id, rep.replica_id) in invalidated

        # Late fenced callbacks from old cell-a / old generation MUST be ignored!
        stale_notice = HostInterruptionNotice(
            kind=InterruptionKind.SPOT_PREEMPTION,
            source=InterruptionSource.WORKER_METADATA,
            detected_at=T0 + timedelta(seconds=7),
            notice_window_s=30,
            detail="late notice from dead cell-a",
        )
        await service.record_replica_interruption(
            replica_id=rep.replica_id,
            notice=stale_notice,
            expected_cell_id="cell-a",
            expected_workload_generation=1,
        )
        await service.record_replica_interruption(
            replica_id=rep.replica_id,
            notice=stale_notice,
            expected_workload_generation=1,
        )
        # Late fenced scrape from old endpoint/gen MUST NOT falsely promote new cell-b replica to READY!
        stale_apply = await service.apply_inference_replica_update(
            rep.replica_id,
            state=InferenceReplicaState.READY,
            expected_cell_id="cell-a",
            expected_endpoint_url=old_endpoint,
            expected_workload_generation=1,
        )
        assert stale_apply is None

        async with repo.transaction() as tx:
            rep_checked = await tx.get_inference_replica(rep.replica_id)
        assert rep_checked is not None
        assert rep_checked.interruption_notice is None
        assert rep_checked.state is InferenceReplicaState.WARMING

        # In-place IP rotation on cell-b MUST refresh endpoint_url even when non-loopback -> non-loopback!
        controller._cell_head_ips["cell-b"] = str(ip_b_rotated)
        await controller.observe_inference_interruptions_once(now=T0 + timedelta(seconds=8))
        async with repo.transaction() as tx:
            rep_rotated = await tx.get_inference_replica(rep.replica_id)
        assert rep_rotated is not None
        assert rep_rotated.endpoint_url == f"http://{ip_b_rotated}:8001"
        assert rep_rotated.metrics_url == f"http://{ip_b_rotated}:8001/metrics"

        # If a surge replacement was spawned while on cell-a, lifecycle MUST promote it out of is_surge
        # (never leaving an orphaned surge TPU) and replica reconcile must converge to desired=1.
        if pre_spawn_surge:
            await controller.reconcile_inference_lifecycle_once(now=T0 + timedelta(seconds=10))
            async with repo.transaction() as tx:
                all_reps = await tx.list_inference_replicas(dep.id)
            assert all(not r.is_surge for r in all_reps)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Property 3: Unreachable probes never kill healthy replicas; definite errors do
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(
    threshold=st.integers(min_value=1, max_value=5),
    unreachable_streak=st.integers(min_value=1, max_value=8),
)
def test_property_unreachable_timeout_never_kills_ready_replica_and_triggers_ingress_sync(
    threshold: int,
    unreachable_streak: int,
) -> None:
    async def _run() -> None:
        repo = InMemoryRepository()
        sealer = InferenceKeySealer(b"prop-unreach-test-secret-000001")
        service = ControlPlaneService(repo, inference_sealer=sealer)
        scraper = _ScriptedScraper()
        agent = _RecordingAgent(synced=[])
        controller = EyvanController(
            repo,
            service,
            settings=EyvanSettings(),
            agent_factory=lambda _cell: agent,  # type: ignore[arg-type,return-value]
            inference_scraper=scraper,
        )
        async with repo.transaction() as tx:
            await tx.put_organization(OrganizationRecord(id="org-u", owner="admin", created_by="admin"))
            await tx.put_project(ProjectRecord(org_id="org-u", id="proj-u", owner="admin", created_by="admin"))
        owner = Principal(
            subject="alice",
            grants=(RoleGrant(role=Role.PROJECT_SUBMITTER, org_id="org-u", project_id="proj-u"),),
        )
        dep, _, _ = await service.create_inference_deployment(
            owner,
            org_id="org-u",
            project_id="proj-u",
            slug="prop-unreach",
            name="Prop Unreach",
            engine_spec=InferenceEngineSpec(engine=InferenceEngineKind.ESURGE, model="Qwen/Test", port=8001),
            capacity_policy=InferenceCapacityPolicy(shape="v6e-8", zones=("us-central2-b",)),
            drain_policy=InferenceDrainPolicy(unhealthy_failure_threshold=threshold),
            autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=1, max_replicas=4),
            idempotency_key="prop-unreach-create",
        )
        await controller.reconcile_inference_replicas_once(now=T0)
        async with repo.transaction() as tx:
            rep = (await tx.list_inference_replicas(dep.id))[0]
            wl = await tx.get_workload(rep.replica_id)
            assert wl is not None
            cell = CellRecord(
                id="cell-u",
                provider="gcp-tpu",
                provider_project="demo",
                region="us-central2",
                zone="us-central2-b",
                accelerator_type="v6e-8",
                capacity_class=CapacityClass.SPOT,
                capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                endpoint="http://127.0.0.1:8090",
                state=CellState.READY,
            )
            await tx.put_cell(cell)
            lease = LeaseRecord(
                id="lease-u",
                workload_id=wl.id,
                cell_id=cell.id,
                org_id=wl.org_id,
                project_id=wl.project_id,
                state=LeaseState.ACTIVE,
                resources=wl.spec.gang,
                fencing_token="fence-u",
                expires_at=T0 + timedelta(hours=1),
            )
            await tx.put_lease(lease)
            await tx.put_workload(
                wl.model_copy(
                    update={
                        "state": WorkloadState.RUNNING,
                        "lease_id": lease.id,
                        "lease_ids": (lease.id,),
                        "service_endpoint": "http://203.0.113.25:8001",
                    }
                )
            )

        await controller.observe_inference_interruptions_once(now=T0)
        await controller.scrape_inference_telemetry_once(now=T0)
        agent.synced.clear()
        controller._cell_ingress_ports_synced.clear()

        # Simulate ISP IP rotation -> repeated TimeoutError (unreachable=True).
        scraper.results[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=False,
            detail="TimeoutError: connect timed out",
            unreachable=True,
        )
        for step in range(1, unreachable_streak + 1):
            t = T0 + timedelta(seconds=step * 2)
            await controller.scrape_inference_telemetry_once(now=t)
            await controller.reconcile_inference_lifecycle_once(now=t)

        async with repo.transaction() as tx:
            rep_after = await tx.get_inference_replica(rep.replica_id)
        assert rep_after is not None
        assert rep_after.state is InferenceReplicaState.READY
        assert rep_after.telemetry.consecutive_health_failures == 0
        assert rep_after.telemetry.last_probe_error == "TimeoutError: connect timed out"
        assert rep_after.telemetry.observed_at == T0  # Staleness preserved during network outage
        assert ("cell-u", (8001,)) in agent.synced

        # Now simulate genuine definite HTTP 503 failures from the replica itself: must drain at threshold!
        scraper.results[rep.replica_id] = InferenceTelemetryScrapeResult(
            ok=False,
            detail="health HTTP 503",
            unreachable=False,
        )
        for step in range(1, threshold + 1):
            t = T0 + timedelta(seconds=100 + step * 2)
            await controller.scrape_inference_telemetry_once(now=t)
            await controller.reconcile_inference_lifecycle_once(now=t)

        async with repo.transaction() as tx:
            rep_failed = await tx.get_inference_replica(rep.replica_id)
        assert rep_failed is not None
        assert rep_failed.state is InferenceReplicaState.DRAINING
        assert rep_failed.telemetry.consecutive_health_failures == threshold
        assert rep_failed.telemetry.last_probe_error == "health HTTP 503"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Property 4: Lifecycle policy monotonicity, honest reasons, & surge bounds
# ---------------------------------------------------------------------------


@settings(max_examples=80, deadline=None)
@given(
    soft_overlap_fraction=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    max_soft_overlap_s=st.integers(min_value=0, max_value=600),
    min_overlap_notice_s=st.integers(min_value=0, max_value=300),
    drain_timeout_s=st.integers(min_value=1, max_value=600),
    safety_margin_s=st.integers(min_value=0, max_value=120),
    max_surge_replicas=st.integers(min_value=0, max_value=4),
    max_replicas=st.integers(min_value=1, max_value=8),
    notice_kind=st.sampled_from(["spot_preemption", "scheduled_maintenance", "host_unhealthy", "operator_drain"]),
    notice_window_s=st.integers(min_value=0, max_value=900),
    has_deadline=st.booleans(),
    elapsed_1=st.integers(min_value=0, max_value=400),
    elapsed_delta=st.integers(min_value=0, max_value=400),
    states=st.lists(
        st.sampled_from(
            [
                ReplicaLifecycleState.PROVISIONING,
                ReplicaLifecycleState.WARMING,
                ReplicaLifecycleState.READY,
                ReplicaLifecycleState.PREEMPTION_WARN,
                ReplicaLifecycleState.DRAINING,
                ReplicaLifecycleState.TERMINATED,
            ]
        ),
        min_size=1,
        max_size=10,
    ),
)
def test_property_lifecycle_policy_monotonicity_reasons_and_surge_budget(
    soft_overlap_fraction: float,
    max_soft_overlap_s: int,
    min_overlap_notice_s: int,
    drain_timeout_s: int,
    safety_margin_s: int,
    max_surge_replicas: int,
    max_replicas: int,
    notice_kind: str,
    notice_window_s: int,
    has_deadline: bool,
    elapsed_1: int,
    elapsed_delta: int,
    states: list[ReplicaLifecycleState],
) -> None:
    policy = DrainPolicyConfig(
        soft_overlap_fraction=soft_overlap_fraction,
        max_soft_overlap_s=max_soft_overlap_s,
        min_overlap_notice_s=min_overlap_notice_s,
        drain_timeout_s=drain_timeout_s,
        safety_margin_s=safety_margin_s,
        max_surge_replicas=max_surge_replicas,
    )
    signal = InterruptionSignal(
        kind=notice_kind,
        detected_at=T0,
        deadline_at=(T0 + timedelta(seconds=notice_window_s)) if has_deadline else None,
        notice_window_s=notice_window_s,
    )
    t1 = T0 + timedelta(seconds=elapsed_1)
    t2 = t1 + timedelta(seconds=elapsed_delta)

    # 1. Effective notice remaining is strictly non-increasing with wall-clock time.
    rem_1 = _effective_notice_seconds(signal, t1)
    rem_2 = _effective_notice_seconds(signal, t2)
    assert rem_2 <= rem_1
    assert rem_1 <= notice_window_s

    # 2. Drain deadline is always >= now and never exceeds the fixed notice deadline minus safety margin.
    d1 = _compute_drain_deadline(now=t1, signal=signal, policy=policy)
    d2 = _compute_drain_deadline(now=t2, signal=signal, policy=policy)
    assert d1 >= t1
    assert d2 >= t2
    safe_cap = T0 + timedelta(seconds=notice_window_s) - timedelta(seconds=safety_margin_s)
    if safe_cap >= t2:
        assert d2 <= safe_cap
        # If neither call was capped by default_deadline, deadline must not drift forward as time advances.
        if d1 < t1 + timedelta(seconds=drain_timeout_s) and d2 < t2 + timedelta(seconds=drain_timeout_s):
            assert d2 <= d1

    # 3. Evaluate actions across arbitrary replica mixes.
    snapshots = [
        ReplicaLifecycleSnapshot(
            replica_id=f"r-{i}",
            state=st_val,
            interruption=signal if st_val in {ReplicaLifecycleState.READY, ReplicaLifecycleState.WARMING} else None,
            soft_overlap_until=(T0 + timedelta(seconds=30)) if st_val is ReplicaLifecycleState.PREEMPTION_WARN else None,
            drain_deadline_at=(T0 + timedelta(seconds=60)) if st_val is ReplicaLifecycleState.DRAINING else None,
            inflight_requests=1 if st_val is ReplicaLifecycleState.DRAINING else 0,
        )
        for i, st_val in enumerate(states)
    ]
    actions = plan_replica_lifecycle_actions(
        snapshots,
        policy=policy,
        max_replicas=max_replicas,
        now=t1,
    )

    # 4. Every inequality printed in a reason string MUST be mathematically true!
    for act in actions:
        match = _INEQUALITY_RE.search(act.reason)
        if match is not None:
            left_s, right_s = int(match.group(1)), int(match.group(2))
            assert left_s < right_s, f"false inequality in reason: {act.reason!r}"

    # 5. Surge budget invariant holds strictly.
    pre_active = sum(
        1
        for s in states
        if s
        in {
            ReplicaLifecycleState.PROVISIONING,
            ReplicaLifecycleState.WARMING,
            ReplicaLifecycleState.READY,
            ReplicaLifecycleState.PREEMPTION_WARN,
        }
    )
    spawned = sum(1 for a in actions if a.spawn_replacement)
    assert spawned <= max(0, (max_replicas + max_surge_replicas) - pre_active)


# ---------------------------------------------------------------------------
# Property 5: Telemetry readiness safety & autoscale hot_standby single-source
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    non_ready_status=st.sampled_from(
        [
            "starting",
            "initializing",
            "loading",
            "warming",
            "not_ready",
            "unready",
            "error",
            "failed",
            "shutting_down",
            "draining",
            "unhealthy",
        ]
    ),
    in_health=st.booleans(),
    use_bool_flag=st.booleans(),
    bool_key=st.sampled_from(["ready", "healthy"]),
    kv_pct=st.floats(min_value=-10.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_property_telemetry_parser_never_marks_non_ready_payloads_ready(
    non_ready_status: str,
    in_health: bool,
    use_bool_flag: bool,
    bool_key: str,
    kv_pct: float,
) -> None:
    metrics_doc: dict[str, object] = {
        "status": "ready",
        "active_requests": -3,
        "engine_metrics": {"m": {"kv_cache_utilization": kv_pct}},
    }
    health_doc: dict[str, object] = {"status": "ready"}
    target_doc = health_doc if in_health else metrics_doc
    if use_bool_flag:
        target_doc[bool_key] = False
    else:
        target_doc["status"] = non_ready_status

    sample = parse_replica_telemetry(
        content_type="application/json",
        body=json.dumps(metrics_doc),
        health_body=json.dumps(health_doc),
        observed_at=T0,
    )
    assert sample.ready is False
    assert sample.running_requests >= 0
    assert sample.waiting_requests >= 0
    if sample.kv_cache_utilization is not None:
        assert 0.0 <= sample.kv_cache_utilization <= 1.0


@settings(max_examples=80, deadline=None)
@given(
    min_replicas=st.integers(min_value=0, max_value=6),
    extra_max=st.integers(min_value=1, max_value=8),
    hot_standby=st.integers(min_value=0, max_value=4),
    desired_offset=st.integers(min_value=0, max_value=6),
    running=st.integers(min_value=0, max_value=100),
    waiting=st.integers(min_value=0, max_value=40),
    kv_util=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    idle_s=st.integers(min_value=0, max_value=1200),
)
def test_property_autoscale_and_reconcile_never_double_count_hot_standby_or_oscillate(
    min_replicas: int,
    extra_max: int,
    hot_standby: int,
    desired_offset: int,
    running: int,
    waiting: int,
    kv_util: float,
    idle_s: int,
) -> None:
    max_replicas = max(1, min_replicas + extra_max)
    desired_replicas = min(max_replicas, desired_offset)
    policy = AutoscalePolicyConfig(
        enabled=True,
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        hot_standby_replicas=hot_standby,
        idle_scale_to_zero_s=300,
    )
    # Effective steady-state target computed by reconcile_inference_replicas_once.
    steady_target = min(max_replicas, desired_replicas + hot_standby) if desired_replicas > 0 else 0
    assert 0 <= steady_target <= max_replicas

    replicas = [
        AutoscaleReplicaLoad(
            replica_id=f"r-{i}",
            is_ready=True,
            is_warming=False,
            is_surge=False,
            running_requests=running if i == 0 else 0,
            waiting_requests=waiting if i == 0 else 0,
            kv_cache_utilization=kv_util,
            observed_at=T0,
        )
        for i in range(steady_target)
    ]

    decision = plan_inference_autoscale(
        desired_replicas=desired_replicas,
        replicas=replicas,
        policy=policy,
        now=T0,
        last_request_at=T0 - timedelta(seconds=idle_s),
    )
    if decision is not None:
        assert 0 <= decision.to_replicas <= max_replicas
        next_target = (
            min(max_replicas, decision.to_replicas + hot_standby)
            if (decision.kind is not AutoscaleActionKind.SCALE_TO_ZERO and decision.to_replicas > 0)
            else 0
        )
        assert 0 <= next_target <= max_replicas

    # Invariant: when min_replicas == 0 and desired_replicas == 0, an empty fleet NEVER oscillates upward.
    if min_replicas == 0 and desired_replicas == 0:
        assert decision is None

    # Invariant: at min_replicas with zero load and hot_standby > 0, desired_replicas stays stable
    # (never bumped upward just to add hot_standby a second time!).
    if desired_replicas == min_replicas and min_replicas > 0 and running == 0 and waiting == 0 and kv_util < 0.2:
        assert decision is None
