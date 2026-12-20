# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Control-plane service tests for Eyvan managed inference deployments."""

from __future__ import annotations

import asyncio
import typing as tp
from datetime import UTC, datetime

import pytest

from eyvan.identity.inference_keys import InferenceKeySealer
from eyvan.records import (
    POOL_ALTERNATES_LABEL,
    POOL_LABEL,
    CapacityClass,
    CapacityPoolRecord,
    HostInterruptionNotice,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionKind,
    InferenceDeploymentState,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaState,
    InterruptionKind,
    InterruptionSource,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    ResourceVector,
    Role,
    RoleGrant,
    WorkloadState,
)
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service._control_plane.shared import (
    AuthorizationError,
    ConflictError,
    NotFoundError,
    service_policy,
)
from eyvan.server.service.control_plane import ControlPlaneService

pytestmark = pytest.mark.fast


def _principal(subject: str, role: Role, *, org_id: str = "org-a", project_id: str = "proj-a") -> Principal:
    return Principal(
        subject=subject,
        grants=(RoleGrant(role=role, org_id=org_id, project_id=project_id),),
    )


async def _bootstrap_service() -> tuple[ControlPlaneService, InMemoryRepository]:
    repo = InMemoryRepository()
    sealer = InferenceKeySealer(b"control-plane-test-secret-bytes-1234")
    service = ControlPlaneService(repo, inference_sealer=sealer)
    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="org-a", owner="admin", created_by="admin"))
        await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="admin", created_by="admin"))
        for idx, zone in enumerate(("us-central2-b", "us-east5-b", "europe-west4-a")):
            await tx.put_capacity_pool(
                CapacityPoolRecord(
                    id=f"pool-v6e8-{idx}",
                    fleet_name="tpu-spot",
                    node_type="v6e-8-spot",
                    provider="gcp",
                    provider_project="demo-gcp",
                    region=zone.rsplit("-", 1)[0],
                    zone=zone,
                    accelerator_type="v6e-8",
                    capacity_class=CapacityClass.SPOT,
                    capacity=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                    allocatable=ResourceVector(cpu=64, memory_gib=256, tpu=8),
                    agent_endpoint=f"http://10.0.0.{idx + 10}:8081",
                )
            )
    return service, repo


def test_create_deployment_secrets_isolation_and_multi_zone_replica_spawn() -> None:
    async def _run() -> None:
        service, repo = await _bootstrap_service()
        owner = _principal("alice", Role.PROJECT_SUBMITTER)
        viewer = _principal("bob", Role.PROJECT_VIEWER)

        dep, raw_key, replayed = await service.create_inference_deployment(
            owner,
            org_id="org-a",
            project_id="proj-a",
            slug="qwen3-27b",
            name="Qwen3 27B Spot Fleet",
            engine_spec=InferenceEngineSpec(
                engine=InferenceEngineKind.ESURGE,
                model="Qwen/Qwen3.8-27B",
                served_model_name="qwen3-27b",
                model_aliases=("qwen-27b",),
                port=8001,
                max_model_len=262144,
                max_num_seqs=8,
                hbm_utilization=0.92,
                compilation_cache_uri="gs://my-bucket/jax_cc/q38",
                reasoning_parser="qwen3",
                tool_parser="qwen3_coder",
            ),
            capacity_policy=InferenceCapacityPolicy(
                fleet="tpu-spot",
                shape="v6e-8",
                zones=("us-central2-b", "us-east5-b", "europe-west4-a"),
                capacity_class=CapacityClass.SPOT,
                spot_strict=True,
                multi_zone_race_width=3,
            ),
            autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=2, max_replicas=8),
            idempotency_key="create-qwen3-27b",
        )
        assert not replayed
        assert raw_key is not None and raw_key.startswith("eyv_inf_")
        assert dep.desired_replicas == 2
        assert dep.state is InferenceDeploymentState.ACTIVE

        # Idempotent replay returns same deployment and no plaintext key.
        dep_replay, replay_key, was_replayed = await service.create_inference_deployment(
            owner,
            org_id="org-a",
            project_id="proj-a",
            slug="qwen3-27b",
            name="Qwen3 27B Spot Fleet",
            engine_spec=dep.engine_spec,
            capacity_policy=dep.capacity_policy,
            autoscale_policy=dep.autoscale_policy,
            idempotency_key="create-qwen3-27b",
        )
        assert was_replayed
        assert replay_key is None
        assert dep_replay.id == dep.id

        # Coordinator workload has zero legacy eyvan.service/* metadata keys.
        async with repo.transaction() as tx:
            coord = await tx.get_workload(dep.coordinator_workload_id)
            assert coord is not None
            assert service_policy(coord.spec.metadata) is None

        # Duplicate slug rejected.
        with pytest.raises(ConflictError):
            await service.create_inference_deployment(
                owner,
                org_id="org-a",
                project_id="proj-a",
                slug="qwen3-27b",
                name="Duplicate",
                engine_spec=dep.engine_spec,
                capacity_policy=dep.capacity_policy,
                idempotency_key="create-dup",
            )

        # Resolve by shared API key & by model/alias.
        resolved = await service.resolve_inference_deployment_by_api_key(raw_key)
        assert resolved is not None and resolved.id == dep.id
        assert await service.resolve_inference_deployment_by_api_key("eyv_inf_wrong") is None
        by_alias = await service.resolve_inference_deployment_for_routing(model="qwen-27b")
        assert by_alias is not None and by_alias.id == dep.id

        # RBAC: viewer can read deployment detail but cannot reveal/rotate key or scale.
        detail = await service.get_inference_deployment_detail(viewer, dep.id)
        assert detail.can_manage is False
        with pytest.raises(AuthorizationError):
            await service.reveal_inference_api_key(viewer, dep.id)
        with pytest.raises(AuthorizationError):
            await service.scale_inference_deployment(viewer, dep.id, desired_replicas=4)

        # Owner can reveal key; audit event never contains raw key.
        revealed, prefix = await service.reveal_inference_api_key(owner, dep.id)
        assert revealed == raw_key
        assert prefix == dep.api_key_prefix
        async with repo.transaction() as tx:
            events = await tx.list_events(entity_id=dep.id)
            assert all(raw_key not in str(ev.payload) for ev in events)

        # Spawn replica: inherits multi-zone POOL_ALTERNATES_LABEL and NEVER embeds plaintext key.
        replica = await service.spawn_inference_replica(dep.id, reason="initial scale")
        assert replica is not None
        assert replica.state is InferenceReplicaState.PROVISIONING
        async with repo.transaction() as tx:
            child_wl = await tx.get_workload(replica.replica_id)
            assert child_wl is not None
            assert child_wl.spec.required_labels[POOL_LABEL] == "pool-v6e8-0"
            assert child_wl.spec.required_labels[POOL_ALTERNATES_LABEL] == "pool-v6e8-1,pool-v6e8-2"
            assert raw_key not in child_wl.model_dump_json()

        # Runtime-config delivers decrypted shared key + real eLarge launch command + JAX cache URI.
        cfg = await service.get_replica_runtime_config(workload=child_wl)
        assert cfg["api_key"] == raw_key
        assert cfg["port"] == 8001
        assert cfg["env"]["JAX_COMPILATION_CACHE_DIR"] == "gs://my-bucket/jax_cc/q38"
        assert cfg["env"]["JAX_ENABLE_COMPILATION_CACHE"] == "true"
        assert cfg["command"][:4] == ["python", "-m", "easydel.scripts.elarge", "--config"]
        assert cfg["command"][4] == "{config_dir}/elarge-serve.yaml"
        assert "elarge-serve.yaml" in cfg["files"]
        import yaml as _yaml

        rendered_doc = _yaml.safe_load(cfg["files"]["elarge-serve.yaml"])
        assert rendered_doc["config"]["model"]["name_or_path"] == "Qwen/Qwen3.8-27B"
        assert rendered_doc["config"]["esurge"]["runtime"]["max_model_len"] == 262144
        assert rendered_doc["config"]["esurge"]["runtime"]["esurge_name"] == "qwen3-27b"
        serve_action = rendered_doc["actions"][-1]["serve"]
        assert serve_action["port"] == 8001
        assert serve_action["require_api_key"] is True
        assert serve_action["admin_key"] == raw_key

        # Rotate key: old key stops authenticating, new key authenticates & bumps revision.
        rotated_dep, new_key = await service.rotate_inference_api_key(owner, dep.id)
        assert rotated_dep.revision == dep.revision + 1
        assert new_key != raw_key
        assert await service.resolve_inference_deployment_by_api_key(raw_key) is None
        found_new = await service.resolve_inference_deployment_by_api_key(new_key)
        assert found_new is not None and found_new.id == dep.id

        # Interruption notice precedence: Spot preemption supersedes maintenance, not vice versa.
        t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        rep_maint = await service.record_replica_interruption(
            replica_id=replica.replica_id,
            notice=HostInterruptionNotice(
                kind=InterruptionKind.SCHEDULED_MAINTENANCE,
                source=InterruptionSource.PROVIDER_POLL,
                detected_at=t0,
                notice_window_s=300,
                detail="5m notice",
            ),
        )
        assert rep_maint.interruption_notice is not None
        assert rep_maint.interruption_notice.kind is InterruptionKind.SCHEDULED_MAINTENANCE

        rep_spot = await service.record_replica_interruption(
            replica_id=replica.replica_id,
            notice=HostInterruptionNotice(
                kind=InterruptionKind.SPOT_PREEMPTION,
                source=InterruptionSource.WORKER_METADATA,
                detected_at=t0,
                notice_window_s=30,
                detail="gcp preempted",
            ),
        )
        assert rep_spot.interruption_notice is not None
        assert rep_spot.interruption_notice.kind is InterruptionKind.SPOT_PREEMPTION

        # Later maintenance notice cannot downgrade an active Spot preemption notice.
        rep_keep_spot = await service.record_replica_interruption(
            replica_id=replica.replica_id,
            notice=HostInterruptionNotice(
                kind=InterruptionKind.SCHEDULED_MAINTENANCE,
                source=InterruptionSource.PROVIDER_POLL,
                detected_at=t0,
                notice_window_s=600,
                detail="slower notice",
            ),
        )
        assert rep_keep_spot.interruption_notice is not None
        assert rep_keep_spot.interruption_notice.kind is InterruptionKind.SPOT_PREEMPTION

        # Delete cancels coordinator and child replica workloads and deletes deployment.
        await service.delete_inference_deployment(owner, dep.id)
        async with repo.transaction() as tx:
            assert await tx.get_inference_deployment(dep.id) is None
            child_after = await tx.get_workload(replica.replica_id)
            assert child_after is not None and child_after.state is WorkloadState.CANCELLED

    asyncio.run(_run())


def test_scale_to_zero_and_atomic_wake_plus_pause_resume() -> None:
    async def _run() -> None:
        service, _ = await _bootstrap_service()
        owner = _principal("alice", Role.PROJECT_SUBMITTER)

        dep, key, _ = await service.create_inference_deployment(
            owner,
            org_id="org-a",
            project_id="proj-a",
            slug="vllm-gpu",
            name="vLLM Zero Scale",
            engine_spec=InferenceEngineSpec(
                engine=InferenceEngineKind.VLLM,
                model="meta-llama/Llama-3.1-8B-Instruct",
                tensor_parallel_size=1,
            ),
            capacity_policy=InferenceCapacityPolicy(shape="a100-80gb", capacity_class=CapacityClass.SPOT),
            autoscale_policy=InferenceAutoscalePolicy(min_replicas=0, target_replicas=0, max_replicas=4),
            idempotency_key="create-vllm-zero",
        )
        assert dep.state is InferenceDeploymentState.SCALED_TO_ZERO
        assert dep.desired_replicas == 0

        assert key and await service.resolve_inference_deployment_by_api_key(key) == dep
        woken, concurrent = await asyncio.gather(
            service.wake_inference_deployment_from_zero(dep.id), service.wake_inference_deployment_from_zero(dep.id)
        )
        assert concurrent.desired_replicas == 1
        assert woken.state is InferenceDeploymentState.ACTIVE
        assert woken.desired_replicas == 1
        decisions = await service.list_inference_decisions(owner, dep.id)
        assert decisions[0].kind is InferenceDecisionKind.WAKE_FROM_ZERO
        assert sum(d.kind is InferenceDecisionKind.WAKE_FROM_ZERO for d in decisions) == 1

        paused = await service.pause_inference_deployment(owner, dep.id)
        assert paused.state is InferenceDeploymentState.PAUSED
        assert await service.resolve_inference_deployment_by_api_key(key) is None
        assert await service.open_inference_telemetry_key_internal(dep.id) == key
        with pytest.raises(NotFoundError):
            await service.open_inference_deployment_key_internal(dep.id)
        with pytest.raises(NotFoundError):
            await service.wake_inference_deployment_from_zero(dep.id)
        assert await service.spawn_inference_replica(dep.id) is None

        resumed = await service.resume_inference_deployment(owner, dep.id)
        assert resumed.state is InferenceDeploymentState.ACTIVE

        zero = await service.scale_inference_deployment(owner, dep.id, desired_replicas=0)
        await service.rotate_inference_api_key(owner, dep.id)
        with pytest.raises(NotFoundError):
            await service.wake_inference_deployment_from_zero(dep.id, expected_deployment=zero)
        assert (await service.get_inference_deployment(owner, dep.id)).state is InferenceDeploymentState.SCALED_TO_ZERO
        for state in (InferenceDeploymentState.DELETING, InferenceDeploymentState.DELETED):
            async with service.repository.transaction() as tx:
                await tx.put_inference_deployment(zero.model_copy(update={"state": state}))
            with pytest.raises(NotFoundError):
                await service.open_inference_telemetry_key_internal(dep.id)
            with pytest.raises(NotFoundError):
                await service.open_inference_deployment_key_internal(dep.id)

    asyncio.run(_run())


@pytest.mark.parametrize("wait_fails", [False, True])
def test_inference_bootstrap_scopes_signal_forwarding_to_the_child(monkeypatch, wait_fails: bool) -> None:
    import base64
    import signal

    from eyvan.worker.runtime import inference_bootstrap

    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGUSR1"):
        signals.append(signal.SIGUSR1)
    original = {sig: signal.getsignal(sig) for sig in signals}
    forwarded = []
    monkeypatch.setattr(inference_bootstrap.os, "killpg", lambda pid, sig: forwarded.append((pid, sig)))

    class Child:
        pid = 123

        def poll(self):
            return None

        def wait(self):
            for sig in signals:
                handler = signal.getsignal(sig)
                assert callable(handler) and handler is not caller_handler
                handler(sig, None)
            assert forwarded == [(self.pid, signal.SIGTERM)] * len(signals)
            if wait_fails:
                raise OSError("wait failed")
            return 17

    def caller_handler(signum, frame):
        pytest.fail("signal was not forwarded to the running child")

    monkeypatch.setattr(inference_bootstrap.subprocess, "Popen", lambda *args, **kwargs: Child())
    env = {"EYVAN_INFERENCE_RUNTIME_CONFIG_B64": base64.b64encode(b'{"command":["test"]}').decode()}
    try:
        for sig in signals:
            signal.signal(sig, caller_handler)
        if wait_fails:
            with pytest.raises(OSError, match="wait failed"):
                inference_bootstrap.main(env)
        else:
            assert inference_bootstrap.main(env) == 17
        assert all(signal.getsignal(sig) is caller_handler for sig in signals)
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)


def test_elarge_config_workflow_hydration_cc_os_flags_and_bootstrap(tmp_path: tp.Any) -> None:
    import os
    import stat
    import sys

    import yaml as _yaml

    from eyvan.records import EasyDeLRuntimeSpec, WorkflowHardwareTemplate, WorkflowVisibility
    from eyvan.server.service.errors import InputError
    from eyvan.worker.runtime import inference_bootstrap

    async def _run() -> None:
        service, repo = await _bootstrap_service()
        owner = _principal("alice", Role.PROJECT_SUBMITTER)

        # 1. Explicit eLarge YAML config + custom OS compilation-cache flags (overrides compilation_cache_uri).
        elarge_doc: dict[str, tp.Any] = {
            "config": {
                "model": {"name_or_path": "Qwen/Qwen3-30B-A3B"},
                "loader": {"dtype": "bfloat16", "param_dtype": "bfloat16"},
                "sharding": {
                    "axis_dims": [1, 1, 1, 1, 8, 1],
                    "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
                },
                "esurge": {
                    "runtime": {
                        "esurge_name": "qwen3-30b-fast",
                        "max_model_len": 131072,
                        "max_num_seqs": 16,
                    },
                    "cache": {
                        "hbm_utilization": 0.9,
                        "max_cache_tokens": 65536,
                        "enable_prefix_caching": True,
                    },
                    "parsing": {"reasoning_parser": "qwen3", "tool_parser": "qwen3_coder"},
                },
            },
            "actions": [
                {
                    "serve": {
                        "host": "127.0.0.1",
                        "port": 11556,
                        "oai_like_processor": True,
                    }
                }
            ],
        }
        dep, raw_key, _ = await service.create_inference_deployment(
            owner,
            org_id="org-a",
            project_id="proj-a",
            slug="elarge-direct",
            name="eLarge Direct Fleet",
            engine_spec=InferenceEngineSpec(
                engine=InferenceEngineKind.ESURGE,
                port=8001,
                elarge_config=elarge_doc,
                compilation_cache_uri="gs://default-bucket/fallback-cc",
                environment={
                    "JAX_COMPILATION_CACHE_DIR": "gs://custom-bucket/read-write-cc",
                    "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "all",
                    "EJKERNEL_COMPILE_CACHE_DIR": "/mnt/cc/ejit",
                    "EJKERNEL_PERSISTENT_CACHE_DIR": "/mnt/cc/ejkernel",
                    "EASYDEL_CACHE_COMPILES": "1",
                    "XLA_FLAGS": "--xla_tpu_scoped_vmem_limit_kib=98304",
                },
            ),
            capacity_policy=InferenceCapacityPolicy(shape="v6e-8", capacity_class=CapacityClass.SPOT),
            autoscale_policy=InferenceAutoscalePolicy(min_replicas=1, target_replicas=1, max_replicas=4),
        )
        assert raw_key is not None
        assert dep.engine_spec.model == "Qwen/Qwen3-30B-A3B"
        assert dep.engine_spec.served_model_name == "qwen3-30b-fast"
        assert dep.engine_spec.max_model_len == 131072
        assert dep.engine_spec.reasoning_parser == "qwen3"

        replica = await service.spawn_inference_replica(dep.id, reason="elarge test")
        assert replica is not None
        async with repo.transaction() as tx:
            child_wl = await tx.get_workload(replica.replica_id)
        assert child_wl is not None
        assert child_wl.spec.environment["JAX_COMPILATION_CACHE_DIR"] == "gs://custom-bucket/read-write-cc"
        assert child_wl.spec.environment["EJKERNEL_COMPILE_CACHE_DIR"] == "/mnt/cc/ejit"
        assert raw_key not in child_wl.model_dump_json()

        rt_cfg = await service.get_replica_runtime_config(workload=child_wl)
        assert rt_cfg["command"] == [
            "python",
            "-m",
            "easydel.scripts.elarge",
            "--config",
            "{config_dir}/elarge-serve.yaml",
        ]
        assert rt_cfg["env"]["JAX_COMPILATION_CACHE_DIR"] == "gs://custom-bucket/read-write-cc"
        assert rt_cfg["env"]["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] == "all"
        assert rt_cfg["env"]["EJKERNEL_COMPILE_CACHE_DIR"] == "/mnt/cc/ejit"
        assert rt_cfg["env"]["XLA_FLAGS"] == "--xla_tpu_scoped_vmem_limit_kib=98304"
        rendered = _yaml.safe_load(rt_cfg["files"]["elarge-serve.yaml"])
        # All custom eLarge sections preserved intact while host/port/require_api_key/admin_key are injected.
        assert rendered["config"]["sharding"]["axis_dims"] == [1, 1, 1, 1, 8, 1]
        assert rendered["config"]["esurge"]["cache"]["max_cache_tokens"] == 65536
        assert rendered["actions"][0]["serve"]["oai_like_processor"] is True
        assert rendered["actions"][0]["serve"]["host"] == "0.0.0.0"
        assert rendered["actions"][0]["serve"]["port"] == 8001
        assert rendered["actions"][0]["serve"]["require_api_key"] is True
        assert rendered["actions"][0]["serve"]["admin_key"] == raw_key

        # 2. Secret literal embedded inside eLarge YAML is rejected before persistence.
        bad_doc = {
            "config": {"model": {"name_or_path": "Qwen/Qwen3-8B"}},
            "actions": [{"serve": {"admin_key": "sk-proj-secretliteral1234567890abcdef"}}],
        }
        with pytest.raises(InputError, match="secret literals"):
            await service.create_inference_deployment(
                owner,
                org_id="org-a",
                project_id="proj-a",
                slug="bad-secret-elarge",
                name="Bad Secret",
                engine_spec=InferenceEngineSpec(engine=InferenceEngineKind.ESURGE, elarge_config=bad_doc),
                capacity_policy=InferenceCapacityPolicy(shape="v6e-8", capacity_class=CapacityClass.SPOT),
            )

        # 3. Linked workflow_id hydrates elarge_config, EasyDeLRuntimeSpec (setup!), and merged OS env.
        wf, rev = await service.create_workflow(
            owner,
            org_id="org-a",
            project_id="proj-a",
            name="Saved eSurge Workflow",
            visibility=WorkflowVisibility.TEAM,
            elarge_config=elarge_doc,
            runtime=EasyDeLRuntimeSpec(
                install_mode="easydel_setup",
                ref="main",
                pin_ref=False,
                resolved_commit="0123456789abcdef0123456789abcdef01234567",
                accelerator="tpu",
            ),
            hardware=WorkflowHardwareTemplate(shape="v6e-8", pods=1),
            environment={"JAX_COMPILATION_CACHE_DIR": "gs://wf-cc/base", "HF_HOME": "/mnt/hf"},
        )
        wf_dep, _, _ = await service.create_inference_deployment(
            owner,
            org_id="org-a",
            project_id="proj-a",
            slug="from-workflow",
            name="Promoted Workflow Fleet",
            engine_spec=InferenceEngineSpec(
                engine=InferenceEngineKind.ESURGE,
                workflow_id=wf.id,
                environment={"JAX_COMPILATION_CACHE_DIR": "gs://override-cc/live"},
            ),
            capacity_policy=InferenceCapacityPolicy(shape="v6e-8", capacity_class=CapacityClass.SPOT),
        )
        assert wf_dep.engine_spec.model == "Qwen/Qwen3-30B-A3B"
        assert wf_dep.engine_spec.workflow_version == rev.version
        assert wf_dep.engine_spec.environment["HF_HOME"] == "/mnt/hf"
        assert wf_dep.engine_spec.environment["JAX_COMPILATION_CACHE_DIR"] == "gs://override-cc/live"
        wf_rep = await service.spawn_inference_replica(wf_dep.id, reason="workflow setup check")
        assert wf_rep is not None
        async with repo.transaction() as tx:
            wf_child = await tx.get_workload(wf_rep.replica_id)
        assert wf_child is not None and wf_child.spec.setup is not None

        # 4. Worker bootstrap materializes 0600 eLarge YAML in 0700 dir, passes OS env flags, and cleans up.
        report_file = tmp_path / "bootstrap_report.json"
        probe_script = (
            "import json, os, pathlib, stat, sys\n"
            "cfg_path = pathlib.Path(sys.argv[1])\n"
            "out = {\n"
            "  'exists': cfg_path.exists(),\n"
            "  'dir': str(cfg_path.parent),\n"
            "  'dir_mode': stat.S_IMODE(cfg_path.parent.stat().st_mode),\n"
            "  'file_mode': stat.S_IMODE(cfg_path.stat().st_mode),\n"
            "  'text': cfg_path.read_text(encoding='utf-8'),\n"
            "  'cc': os.environ.get('JAX_COMPILATION_CACHE_DIR'),\n"
            "  'ejit': os.environ.get('EJKERNEL_COMPILE_CACHE_DIR'),\n"
            "  'xla': os.environ.get('XLA_FLAGS'),\n"
            "}\n"
            f"pathlib.Path({str(report_file)!r}).write_text(json.dumps(out), encoding='utf-8')\n"
        )
        fake_cfg = {
            **rt_cfg,
            "command": [sys.executable, "-c", probe_script, "{config_dir}/elarge-serve.yaml"],
        }
        orig_fetch = inference_bootstrap.fetch_replica_runtime_config
        orig_watcher = inference_bootstrap.CloudInterruptionWatcher

        class _NoopWatcher:
            def __init__(self, **_kwargs: tp.Any) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self, timeout_s: float = 1.0) -> None:
                pass

        inference_bootstrap.fetch_replica_runtime_config = lambda **_kw: fake_cfg  # type: ignore[assignment]
        inference_bootstrap.CloudInterruptionWatcher = _NoopWatcher  # type: ignore[assignment,misc]
        try:
            rc = inference_bootstrap.main(
                {
                    **os.environ,
                    "EYVAN_WORKLOAD_ID": replica.replica_id,
                    "EYVAN_WORKLOAD_TOKEN": "tok-test",
                    "EYVAN_CONTROL_PLANE_URL": "http://127.0.0.1:8080",
                    "EYVAN_RANK": "1",
                }
            )
        finally:
            inference_bootstrap.fetch_replica_runtime_config = orig_fetch
            inference_bootstrap.CloudInterruptionWatcher = orig_watcher

        assert rc == 0
        import json as _json

        report = _json.loads(report_file.read_text(encoding="utf-8"))
        assert report["exists"] is True
        assert report["dir_mode"] == stat.S_IRWXU
        assert report["file_mode"] == (stat.S_IRUSR | stat.S_IWUSR)
        assert report["cc"] == "gs://custom-bucket/read-write-cc"
        assert report["ejit"] == "/mnt/cc/ejit"
        assert report["xla"] == "--xla_tpu_scoped_vmem_limit_kib=98304"
        assert raw_key in report["text"]
        assert not os.path.exists(report["dir"])

    asyncio.run(_run())
