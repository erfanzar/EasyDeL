# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable EasyDeL workflow records, repository backends, LocalJSON v12, and Alembic 0025."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from pydantic import ValidationError
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from eyvan._internal.compat import UTC
from eyvan.records import (
    CrossRegionTransferPolicy,
    EasyDeLRuntimeSpec,
    EasyDeLWorkflowMode,
    HookInputField,
    PriorityBand,
    ResearchPlanRecord,
    TpuChipRequest,
    WorkflowCallableHook,
    WorkflowHardwareTemplate,
    WorkflowHookTarget,
    WorkflowLaunchRecord,
    WorkflowPackageSpec,
    WorkflowRecord,
    WorkflowRevisionRecord,
    WorkflowTrackingTemplate,
    WorkflowVisibility,
    WorkloadDefinition,
)
from eyvan.server.persistence.local import (
    LOCAL_CONTROL_PLANE_RESEARCH_SCHEMA_VERSION,
    LOCAL_CONTROL_PLANE_SCHEMA_VERSION,
    LOCAL_CONTROL_PLANE_WORKFLOWS_SCHEMA_VERSION,
    LocalControlPlaneV11Document,
    LocalControlPlaneV12Document,
    LocalJsonRepository,
    local_control_plane_document,
)
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.migrate import build_alembic_config
from eyvan.server.persistence.sqlalchemy import SCHEMA_REVISION, Base, SqlAlchemyRepository, create_schema
from eyvan.server.persistence.state import ControlPlaneState

T0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
SHA_A = hashlib.sha256(b"revision-a").hexdigest()
SHA_B = hashlib.sha256(b"revision-b").hexdigest()


def _sample_runtime() -> EasyDeLRuntimeSpec:
    git_pkg = WorkflowPackageSpec(
        id="pkg_muon",
        kind="git",
        label="my-muon-opt",
        repo="alice/muon-opt",
        ref="main",
        resolved_commit="9f2a1b3c4d5e6f708192a3b4c5d6e7f8091a2b3c",
        subdirectory="packages/muon",
        extras=("tpu",),
        no_deps=True,
        editable=False,
        auth_secret_mount="GH_TOKEN",
    )
    pypi_pkg = WorkflowPackageSpec(
        id="pkg_optax",
        kind="pypi",
        label="optax",
        package_spec="optax>=0.2.4",
        no_deps=False,
    )
    hook = WorkflowCallableHook(
        id="hook_reward",
        label="Strict Math Reward",
        target=WorkflowHookTarget.REWARD_FUNC,
        entrypoint="muon_opt.rewards:make_math_reward",
        invoke_mode="factory",
        inputs={"ns_steps": 5, "strict": True, "weight": 1.5, "tags": ["math", "exact"]},
        input_schema=(
            HookInputField(name="ns_steps", value_type="int", default=5, required=True, description="Newton steps"),
            HookInputField(name="strict", value_type="bool", default=True, description="Strict format check"),
            HookInputField(name="weight", value_type="float", default=1.0),
            HookInputField(name="tags", value_type="json", default=["math"]),
            HookInputField(name="mode", value_type="str", default="exact"),
        ),
        source_package_id="pkg_muon",
        enabled=True,
    )
    return EasyDeLRuntimeSpec(
        install_mode="easydel_setup",
        repo="erfanzar/EasyDeL",
        ref="main",
        resolved_commit="a" * 40,
        pin_ref=True,
        accelerator="tpu",
        torch_cpu=True,
        extra_dependencies=("datasets>=3.0",),
        extra_packages=(git_pkg, pypi_pkg),
        python_imports=("muon_opt.register",),
        python_hooks=(hook,),
        python_executable="python3",
        config_filename="easydel-workflow.yaml",
        extra_elarge_args=("--verbose",),
        setup_timeout_seconds=1200,
    )


def _sample_workflow(
    workflow_id: str = "wf_000000000000000000000001",
    *,
    org_id: str = "acme",
    project_id: str = "research",
    owner: str = "alice",
    name: str = "qwen3-agentflow-gspo",
    mode: EasyDeLWorkflowMode = EasyDeLWorkflowMode.AGENT_FLOW,
    visibility: WorkflowVisibility = WorkflowVisibility.SHARED,
    archived: bool = False,
    forked_from_id: str | None = None,
    forked_from_version: int | None = None,
    updated_at: datetime = T0,
) -> WorkflowRecord:
    return WorkflowRecord(
        id=workflow_id,
        org_id=org_id,
        project_id=project_id,
        owner=owner,
        name=name,
        description="AgentFlow + GSPO with custom optimizer and strict reward",
        mode=mode,
        trainer_type="agent_flow",
        actions=("train", "eval"),
        model_name="Qwen/Qwen3-8B",
        tags=("rl", "math"),
        visibility=visibility,
        shared_with=("bob",),
        forked_from_id=forked_from_id,
        forked_from_version=forked_from_version,
        latest_version=2,
        launch_count=1,
        fork_count=0,
        last_launched_at=T0 + timedelta(minutes=5),
        last_workload_id="wl-1",
        archived=archived,
        created_at=T0,
        updated_at=updated_at,
    )


def _sample_revision(
    workflow_id: str = "wf_000000000000000000000001",
    *,
    version: int = 1,
    content_sha256: str = SHA_A,
    created_at: datetime = T0,
) -> WorkflowRevisionRecord:
    return WorkflowRevisionRecord(
        workflow_id=workflow_id,
        version=version,
        author="alice",
        change_note=f"revision {version}",
        elarge_config={
            "model": {"name_or_path": "Qwen/Qwen3-8B"},
            "sharding": {"axis_dims": [1, 16, 1, 1, 4, 1]},
            "trainer": {"trainer_type": "agent_flow", "learning_rate": 2e-6},
            "actions": ["train", "eval"],
        },
        elarge_yaml_raw="# comment preserved\nmodel:\n  name_or_path: Qwen/Qwen3-8B\n",
        runtime=_sample_runtime(),
        hardware=WorkflowHardwareTemplate(
            fleet="tpu-main",
            shape="v5p-8",
            pods=1,
            zone="us-central1-a",
            tpu_chips=TpuChipRequest(count=4, indexes=(0, 1, 2, 3)),
            priority_band=PriorityBand.INTERACTIVE,
            estimated_duration_seconds=14_400,
            max_retries=2,
            max_failure_retries=1,
            max_preemption_retries=5,
            checkpointable=True,
            checkpoint_hook="python -m easydel.scripts.checkpoint",
            checkpoint_output_uri="gs://acme-ckpts/wf1",
            checkpoint_grace_seconds=120,
            reclaim_policy="requeue",
            named_assets=("hf://Qwen/Qwen3-8B",),
            cross_region_transfer_policy=CrossRegionTransferPolicy.WARN,
        ),
        tracking=WorkflowTrackingTemplate(
            auto_link_eyvan_track=True,
            experiment_id="exp-1",
            run_group="qwen3-rl",
            run_tags=("gspo", "v1"),
            run_visibility=WorkflowVisibility.TEAM,
            report_progress=True,
        ),
        environment={"EASYDEL_LOG_LEVEL": "INFO"},
        secret_mounts={
            "HF_TOKEN": "gcp-secret://acme-prod/hf-token/latest",
            "GH_TOKEN": "file:///run/secrets/gh-token",
        },
        labels={"team": "post-training"},
        content_sha256=content_sha256,
        created_at=created_at,
    )


def _sample_launch(
    launch_id: str = "wfl_000000000000000000000001",
    *,
    workflow_id: str = "wf_000000000000000000000001",
    workflow_version: int = 1,
    workload_id: str = "wl-1",
    created_at: datetime = T0 + timedelta(minutes=5),
) -> WorkflowLaunchRecord:
    return WorkflowLaunchRecord(
        id=launch_id,
        workflow_id=workflow_id,
        workflow_version=workflow_version,
        org_id="acme",
        project_id="research",
        launched_by="bob",
        workload_id=workload_id,
        fleet="tpu-main",
        shape="v5p-8",
        pods=1,
        zone="us-central1-a",
        resolved_commit="a" * 40,
        experiment_id="exp-1",
        overrides_summary={"trainer.learning_rate": 1e-6},
        created_at=created_at,
    )


def _sample_research_plan() -> ResearchPlanRecord:
    return ResearchPlanRecord(
        id="rp_0123456789abcdef",
        subject="alice",
        org_id="acme",
        project_id="research",
        title="sweep",
        jobs=({"name": "a", "spec": {"name": "a", "execution": {"kind": "command", "command": "echo hi"}}},),
        budget={"max_jobs": 2, "max_chip_hours": 4, "max_wall_seconds": 3600},
    )


def test_workflow_records_roundtrip_and_validation() -> None:
    workflow = _sample_workflow()
    revision = _sample_revision()
    launch = _sample_launch()

    assert WorkflowRecord.model_validate_json(workflow.model_dump_json()) == workflow
    assert WorkflowRevisionRecord.model_validate_json(revision.model_dump_json()) == revision
    assert WorkflowLaunchRecord.model_validate_json(launch.model_dump_json()) == launch
    assert revision.key == (workflow.id, 1)

    # WorkloadDefinition remains untouched and forbids workflow fields.
    with pytest.raises(ValidationError):
        WorkloadDefinition.model_validate(
            {
                "name": "plain-job",
                "execution": {"kind": "command", "command": "echo ok"},
                "workflow_id": workflow.id,
            }
        )


def test_workflow_package_spec_and_hook_validators() -> None:
    # Git package requires repo; PyPI package requires package_spec.
    with pytest.raises(ValidationError, match="requires repo"):
        WorkflowPackageSpec(id="pkg_bad_git", kind="git")
    with pytest.raises(ValidationError, match="requires package_spec"):
        WorkflowPackageSpec(id="pkg_bad_pypi", kind="pypi")
    with pytest.raises(ValidationError, match="installer option"):
        WorkflowPackageSpec(id="pkg_opt", kind="pypi", package_spec="-r requirements.txt")
    with pytest.raises(ValidationError, match="relative path"):
        WorkflowPackageSpec(id="pkg_traversal", kind="git", repo="alice/repo", subdirectory="../escape")
    with pytest.raises(ValidationError, match="shell identifier"):
        WorkflowPackageSpec(id="pkg_secret", kind="git", repo="alice/repo", auth_secret_mount="BAD-NAME")

    # HookInputField checks identifier name and typed defaults.
    with pytest.raises(ValidationError, match="Python identifier"):
        HookInputField(name="not-valid", value_type="str")
    with pytest.raises(ValidationError, match="integer"):
        HookInputField(name="steps", value_type="int", default=True)
    with pytest.raises(ValidationError, match="number"):
        HookInputField(name="lr", value_type="float", default="1e-5")

    # WorkflowCallableHook enforces strict module:callable syntax and unique schema names.
    with pytest.raises(ValidationError, match=r"module\.path:callable_name"):
        WorkflowCallableHook(
            id="h1",
            label="Bad Hook",
            target=WorkflowHookTarget.PRE_INIT,
            entrypoint="os.system('rm -rf /')",
        )
    with pytest.raises(ValidationError, match="unique"):
        WorkflowCallableHook(
            id="h2",
            label="Dup Inputs",
            target=WorkflowHookTarget.REWARD_FUNC,
            entrypoint="pkg.mod:fn",
            input_schema=(
                HookInputField(name="alpha", value_type="float", default=0.5),
                HookInputField(name="alpha", value_type="float", default=1.0),
            ),
        )
    with pytest.raises(ValidationError, match="Python identifier"):
        WorkflowCallableHook(
            id="h3",
            label="Bad Input Key",
            target=WorkflowHookTarget.CUSTOM_STEP,
            entrypoint="pkg.mod:step",
            inputs={"bad-key": 1},
        )

    # EasyDeLRuntimeSpec validates imports, dangling package edges, filenames, and extra_dependencies.
    with pytest.raises(ValidationError, match="dotted Python module"):
        EasyDeLRuntimeSpec(python_imports=("bad module; import os",))
    with pytest.raises(ValidationError, match="unknown source_package_id"):
        EasyDeLRuntimeSpec(
            python_hooks=(
                WorkflowCallableHook(
                    id="h_dangle",
                    label="Dangling",
                    target=WorkflowHookTarget.PRE_ACTION,
                    entrypoint="pkg.mod:fn",
                    source_package_id="pkg_missing",
                ),
            )
        )
    with pytest.raises(ValidationError, match="plain filename"):
        EasyDeLRuntimeSpec(config_filename="../escape.yaml")
    with pytest.raises(ValidationError, match="installer option"):
        EasyDeLRuntimeSpec(extra_dependencies=("--index-url=https://evil.example",))


def test_workflow_record_and_revision_contract_validators() -> None:
    with pytest.raises(ValidationError, match="provided together"):
        _sample_workflow(forked_from_id="wf_parent", forked_from_version=None)
    with pytest.raises(ValidationError, match="cannot be forked from itself"):
        _sample_workflow(
            workflow_id="wf_same",
            forked_from_id="wf_same",
            forked_from_version=1,
        )
    with pytest.raises(ValidationError, match="pods=1"):
        WorkflowHardwareTemplate(pods=2, tpu_chips=TpuChipRequest(count=2))
    with pytest.raises(ValidationError, match="checkpoint_hook and checkpoint_output_uri"):
        WorkflowHardwareTemplate(checkpointable=True)
    with pytest.raises(ValidationError, match="checkpoint_hook and checkpoint_output_uri"):
        WorkflowHardwareTemplate(checkpointable=True, checkpoint_output_uri="gs://acme-ckpts/wf1")
    with pytest.raises(ValidationError, match="checkpoint_hook and checkpoint_output_uri"):
        WorkflowHardwareTemplate(checkpointable=True, checkpoint_hook="save_ckpt.sh")
    with pytest.raises(ValidationError, match="require checkpointable=true"):
        WorkflowHardwareTemplate(checkpointable=False, checkpoint_hook="save_ckpt.sh")
    with pytest.raises(ValidationError, match="require checkpointable=true"):
        WorkflowHardwareTemplate(checkpointable=False, checkpoint_output_uri="gs://acme-ckpts/wf1")
    valid_ckpt_hw = WorkflowHardwareTemplate(
        checkpointable=True,
        checkpoint_hook="save_ckpt.sh",
        checkpoint_output_uri="gs://acme-ckpts/wf1",
    )
    assert valid_ckpt_hw.checkpointable is True
    with pytest.raises(ValidationError, match="collides with the workload environment"):
        WorkflowRevisionRecord(
            workflow_id="wf_1",
            version=1,
            author="alice",
            elarge_config={},
            environment={"HF_TOKEN": "placeholder"},
            secret_mounts={"HF_TOKEN": "gcp-secret://acme/hf/latest"},
            content_sha256=SHA_A,
        )
    with pytest.raises(ValidationError, match="unknown scheme"):
        WorkflowRevisionRecord(
            workflow_id="wf_1",
            version=1,
            author="alice",
            elarge_config={},
            secret_mounts={"HF_TOKEN": "http://not-a-secret"},
            content_sha256=SHA_A,
        )
    with pytest.raises(ValidationError, match="reserved by Eyvan"):
        WorkflowRevisionRecord(
            workflow_id="wf_1",
            version=1,
            author="alice",
            elarge_config={},
            environment={"EYVAN_WORKLOAD_ID": "spoof"},
            content_sha256=SHA_A,
        )


@pytest.mark.parametrize("backend", ["memory", "local", "sql"])
@pytest.mark.asyncio
async def test_workflow_repository_crud_and_reopen_in_every_backend(backend: str, tmp_path: Path) -> None:
    engine: AsyncEngine | None = None
    json_path = tmp_path / "control-plane.json"
    db_path = tmp_path / "plane.db"

    def _open_repo() -> InMemoryRepository | LocalJsonRepository | SqlAlchemyRepository:
        if backend == "memory":
            return InMemoryRepository()
        if backend == "local":
            return LocalJsonRepository(json_path)
        assert engine is not None
        return SqlAlchemyRepository(engine)

    if backend == "sql":
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        await create_schema(engine)

    repo = _open_repo()
    try:
        await repo.open()

        wf_old = _sample_workflow(
            "wf_000000000000000000000001",
            org_id="acme",
            project_id="proj-a",
            updated_at=T0,
        )
        wf_new = _sample_workflow(
            "wf_000000000000000000000002",
            org_id="acme",
            project_id="proj-a",
            name="sft-baseline",
            mode=EasyDeLWorkflowMode.SFT,
            visibility=WorkflowVisibility.TEAM,
            updated_at=T0 + timedelta(minutes=10),
        )
        wf_archived = _sample_workflow(
            "wf_000000000000000000000003",
            org_id="acme",
            project_id="proj-a",
            name="old-archived",
            archived=True,
            updated_at=T0 + timedelta(minutes=20),
        )
        wf_other_project = _sample_workflow(
            "wf_000000000000000000000004",
            org_id="acme",
            project_id="proj-b",
            name="other-project",
            updated_at=T0 + timedelta(minutes=30),
        )
        wf_other_org = _sample_workflow(
            "wf_000000000000000000000005",
            org_id="beta",
            project_id="proj-a",
            name="other-org",
            updated_at=T0 + timedelta(minutes=40),
        )

        rev1 = _sample_revision(wf_old.id, version=1, content_sha256=SHA_A, created_at=T0)
        rev2 = _sample_revision(
            wf_old.id,
            version=2,
            content_sha256=SHA_B,
            created_at=T0 + timedelta(minutes=2),
        )
        rev_other = _sample_revision(wf_new.id, version=1, content_sha256=SHA_A, created_at=T0)

        launch1 = _sample_launch(
            "wfl_000000000000000000000001",
            workflow_id=wf_old.id,
            workflow_version=1,
            workload_id="wl-101",
            created_at=T0 + timedelta(minutes=5),
        )
        launch2 = _sample_launch(
            "wfl_000000000000000000000002",
            workflow_id=wf_old.id,
            workflow_version=2,
            workload_id="wl-102",
            created_at=T0 + timedelta(minutes=15),
        )
        launch_other = _sample_launch(
            "wfl_000000000000000000000003",
            workflow_id=wf_new.id,
            workflow_version=1,
            workload_id="wl-201",
            created_at=T0 + timedelta(minutes=25),
        )

        async with repo.transaction() as tx:
            for workflow in (wf_old, wf_new, wf_archived, wf_other_project, wf_other_org):
                await tx.put_workflow(workflow)
            # Insert revisions out of order to verify sorted retrieval.
            await tx.put_workflow_revision(rev2)
            await tx.put_workflow_revision(rev1)
            await tx.put_workflow_revision(rev_other)
            await tx.put_workflow_launch(launch1)
            await tx.put_workflow_launch(launch2)
            await tx.put_workflow_launch(launch_other)

        # Rollback must discard uncommitted workflow writes.
        with pytest.raises(RuntimeError, match="abort"):
            async with repo.transaction() as tx:
                await tx.put_workflow(_sample_workflow("wf_000000000000000000000099"))
                raise RuntimeError("abort")

        # Duplicate workload_id across distinct launches is rejected in every backend.
        with pytest.raises((ValueError, IntegrityError)):
            async with repo.transaction() as tx:
                await tx.put_workflow_launch(
                    _sample_launch(
                        "wfl_000000000000000000000099",
                        workflow_id=wf_old.id,
                        workload_id="wl-101",
                    )
                )

        if backend != "memory":
            await repo.close()
            repo = _open_repo()
            await repo.open()

        async with repo.transaction() as tx:
            assert await tx.get_workflow("wf_000000000000000000000099") is None
            assert await tx.get_workflow(wf_old.id) == wf_old

            # Scope + archive filtering + newest-updated-first ordering.
            active_proj_a = await tx.list_workflows(org_id="acme", project_id="proj-a")
            assert [w.id for w in active_proj_a] == [wf_new.id, wf_old.id]

            all_proj_a = await tx.list_workflows(org_id="acme", project_id="proj-a", include_archived=True)
            assert [w.id for w in all_proj_a] == [wf_archived.id, wf_new.id, wf_old.id]

            acme_active = await tx.list_workflows(org_id="acme")
            assert [w.id for w in acme_active] == [wf_other_project.id, wf_new.id, wf_old.id]

            # Revisions ordered ascending by version.
            assert await tx.get_workflow_revision(wf_old.id, 1) == rev1
            assert await tx.get_workflow_revision(wf_old.id, 99) is None
            assert await tx.list_workflow_revisions(wf_old.id) == [rev1, rev2]

            # Launches ordered newest first, respecting limit.
            assert await tx.list_workflow_launches(wf_old.id) == [launch2, launch1]
            assert await tx.list_workflow_launches(wf_old.id, limit=1) == [launch2]
            assert await tx.list_workflow_launches(wf_old.id, limit=0) == []
            assert await tx.get_workflow_launch_by_workload("wl-102") == launch2
            assert await tx.get_workflow_launch_by_workload("wl-missing") is None

            # Hard delete removes workflow, its revisions, and its launches without harming siblings.
            await tx.delete_workflow(wf_old.id)
            assert await tx.get_workflow(wf_old.id) is None
            assert await tx.list_workflow_revisions(wf_old.id) == []
            assert await tx.list_workflow_launches(wf_old.id) == []
            assert await tx.get_workflow_launch_by_workload("wl-101") is None
            assert await tx.get_workflow(wf_new.id) == wf_new
            assert await tx.list_workflow_revisions(wf_new.id) == [rev_other]
            assert await tx.get_workflow_launch_by_workload("wl-201") == launch_other
    finally:
        await repo.close()
        if engine is not None:
            await engine.dispose()


@pytest.mark.asyncio
async def test_local_json_repository_schema_v11_to_v12_and_rollback_safety(tmp_path: Path) -> None:
    path = tmp_path / "control-plane.json"
    workflow = _sample_workflow()
    revision = _sample_revision(workflow.id, version=1)
    launch = _sample_launch(workflow_id=workflow.id, workflow_version=1, workload_id="wl-v12")
    plan = _sample_research_plan()

    # Empty state emits v2; state with a research plan and zero workflows stays at v11.
    assert local_control_plane_document(ControlPlaneState()).version == LOCAL_CONTROL_PLANE_SCHEMA_VERSION
    assert (
        local_control_plane_document(ControlPlaneState(research_plans={plan.id: plan})).version
        == LOCAL_CONTROL_PLANE_RESEARCH_SCHEMA_VERSION
    )

    # Older v11 encoder refuses to silently drop workflows, revisions, or launches.
    for state in (
        ControlPlaneState(workflows={workflow.id: workflow}),
        ControlPlaneState(workflow_revisions={revision.key: revision}),
        ControlPlaneState(workflow_launches={launch.id: launch}),
    ):
        with pytest.raises(ValueError, match="v12"):
            LocalControlPlaneV11Document.from_state(state)
        assert local_control_plane_document(state).version == LOCAL_CONTROL_PLANE_WORKFLOWS_SCHEMA_VERSION

    # Duplicate identities are rejected by v12 document validation.
    with pytest.raises(ValidationError, match="unique IDs"):
        LocalControlPlaneV12Document(workflows=(workflow, workflow))
    with pytest.raises(ValidationError, match="unique workflow/version"):
        LocalControlPlaneV12Document(workflow_revisions=(revision, revision))
    with pytest.raises(ValidationError, match="unique workload IDs"):
        LocalControlPlaneV12Document(
            workflow_launches=(
                launch,
                _sample_launch("wfl_000000000000000000000002", workflow_id=workflow.id, workload_id=launch.workload_id),
            )
        )

    # Disk persistence stays at v11 with only a research plan, bumps to v12 on workflow save,
    # reloads identically, and drops back to v11 once the workflow is hard-deleted.
    repo = LocalJsonRepository(path)
    await repo.open()
    try:
        async with repo.transaction() as tx:
            await tx.put_research_plan(plan)
        assert json.loads(path.read_text())["version"] == LOCAL_CONTROL_PLANE_RESEARCH_SCHEMA_VERSION == 11

        async with repo.transaction() as tx:
            await tx.put_workflow(workflow)
            await tx.put_workflow_revision(revision)
            await tx.put_workflow_launch(launch)
        raw_v12 = json.loads(path.read_text())
        assert raw_v12["version"] == LOCAL_CONTROL_PLANE_WORKFLOWS_SCHEMA_VERSION == 12
        assert len(raw_v12["workflows"]) == 1
        assert len(raw_v12["workflow_revisions"]) == 1
        assert len(raw_v12["workflow_launches"]) == 1
    finally:
        await repo.close()

    reopened = LocalJsonRepository(path)
    await reopened.open()
    try:
        async with reopened.transaction() as tx:
            assert await tx.get_workflow(workflow.id) == workflow
            assert await tx.get_workflow_revision(workflow.id, 1) == revision
            assert await tx.get_workflow_launch_by_workload("wl-v12") == launch
            assert await tx.get_research_plan(plan.id) == plan

            await tx.delete_workflow(workflow.id)
        assert json.loads(path.read_text())["version"] == LOCAL_CONTROL_PLANE_RESEARCH_SCHEMA_VERSION == 11
    finally:
        await reopened.close()


def test_alembic_0025_workflows_upgrade_downgrade_and_constraints(tmp_path: Path) -> None:
    import asyncio

    db_path = tmp_path / "alembic_0025.db"
    database_url = f"sqlite+aiosqlite:///{db_path}"
    alembic_cfg = build_alembic_config(database_url)

    async def _seed_0024_stamp() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
                await conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('0024_research_plans')"))
        finally:
            await engine.dispose()

    asyncio.run(_seed_0024_stamp())

    # Upgrade 0024_research_plans -> head (0025_workflows) directly via Alembic.
    command.upgrade(alembic_cfg, "head")

    async def _verify_upgraded() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as conn:

                def _inspect(sync_conn):
                    insp = inspect(sync_conn)
                    tables = set(insp.get_table_names())
                    wf_indexes = {idx["name"] for idx in insp.get_indexes("workflows")}
                    launch_indexes = {idx["name"]: idx["unique"] for idx in insp.get_indexes("workflow_launches")}
                    rev_pk = insp.get_pk_constraint("workflow_revisions")["constrained_columns"]
                    return tables, wf_indexes, launch_indexes, rev_pk

                tables, wf_indexes, launch_indexes, rev_pk = await conn.run_sync(_inspect)
                version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                assert version == SCHEMA_REVISION == "0025_workflows"
                assert {"workflows", "workflow_revisions", "workflow_launches"} <= tables
                assert {
                    "ix_workflows_org_id",
                    "ix_workflows_project_id",
                    "ix_workflows_owner",
                    "ix_workflows_visibility",
                    "ix_workflows_mode",
                    "ix_workflows_trainer_type",
                    "ix_workflows_forked_from_id",
                    "ix_workflows_archived",
                    "ix_workflows_updated_at",
                    "ix_workflows_scope_vis",
                } <= wf_indexes
                assert rev_pk == ["workflow_id", "version"]
                assert launch_indexes["ix_workflow_launches_workload_id"]
                assert "ix_workflow_launches_wf_created" in launch_indexes

            # CheckConstraint("version >= 1") must hold at the SQL engine level.
            with pytest.raises(IntegrityError):
                async with engine.begin() as conn:
                    await conn.execute(
                        text(
                            "INSERT INTO workflow_revisions (workflow_id, version, content_sha256, created_at, data) "
                            "VALUES ('wf_1', 0, :sha, '2026-05-01T12:00:00+00:00', '{}')"
                        ),
                        {"sha": SHA_A},
                    )

            # Repository operates seamlessly against the Alembic-migrated tables.
            repo = SqlAlchemyRepository(engine)
            await repo.open()
            workflow = _sample_workflow()
            revision = _sample_revision(workflow.id, version=1)
            launch = _sample_launch(workflow_id=workflow.id, workflow_version=1, workload_id="wl-alembic")
            async with repo.transaction() as tx:
                await tx.put_workflow(workflow)
                await tx.put_workflow_revision(revision)
                await tx.put_workflow_launch(launch)
            async with repo.transaction() as tx:
                assert await tx.get_workflow(workflow.id) == workflow
                assert await tx.get_workflow_revision(workflow.id, 1) == revision
                assert await tx.get_workflow_launch_by_workload("wl-alembic") == launch
        finally:
            await engine.dispose()

    asyncio.run(_verify_upgraded())

    # Downgrade cleanly back to 0024_research_plans.
    command.downgrade(alembic_cfg, "0024_research_plans")

    async def _verify_downgraded() -> None:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as conn:
                tables = await conn.run_sync(lambda sync_conn: set(inspect(sync_conn).get_table_names()))
                version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                assert version == "0024_research_plans"
                assert not ({"workflows", "workflow_revisions", "workflow_launches"} & tables)
        finally:
            await engine.dispose()

    asyncio.run(_verify_downgraded())


def test_alembic_0025_offline_postgres_ddl_and_orm_metadata() -> None:
    # Verify ORM metadata declares the exact tables and composite indexes.
    assert {"workflows", "workflow_revisions", "workflow_launches"} <= set(Base.metadata.tables)
    assert "ix_workflows_scope_vis" in {idx.name for idx in Base.metadata.tables["workflows"].indexes}
    assert "ix_workflow_launches_wf_created" in {idx.name for idx in Base.metadata.tables["workflow_launches"].indexes}

    # Verify offline PostgreSQL upgrade & downgrade SQL emission.
    pg_cfg = build_alembic_config("postgresql+asyncpg://eyvan@127.0.0.1:5432/eyvan")
    upgrade_sql = io.StringIO()
    with redirect_stdout(upgrade_sql):
        command.upgrade(pg_cfg, "0024_research_plans:0025_workflows", sql=True)
    sql = upgrade_sql.getvalue()
    assert "CREATE TABLE workflows (" in sql
    assert "CREATE TABLE workflow_revisions (" in sql
    assert "CREATE TABLE workflow_launches (" in sql
    assert "ck_workflow_revisions_version_positive" in sql
    assert "CREATE INDEX ix_workflows_scope_vis ON workflows" in sql
    assert "CREATE UNIQUE INDEX ix_workflow_launches_workload_id ON workflow_launches" in sql
    assert "CREATE INDEX ix_workflow_launches_wf_created ON workflow_launches" in sql

    downgrade_sql = io.StringIO()
    with redirect_stdout(downgrade_sql):
        command.downgrade(pg_cfg, "0025_workflows:0024_research_plans", sql=True)
    down = downgrade_sql.getvalue()
    assert "DROP TABLE workflow_launches" in down
    assert "DROP TABLE workflow_revisions" in down
    assert "DROP TABLE workflows" in down
