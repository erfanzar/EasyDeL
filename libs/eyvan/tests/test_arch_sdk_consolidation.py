# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted regression and architectural invariant tests for SDK/CLI/storage/artifacts consolidation."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import logging
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from eyvan._internal.access_logging import QueryRedactionFilter, redact_request_target
from eyvan._internal.owner_only_store import atomic_write_text
from eyvan._internal.workspace import WorkspaceError, build_workspace, extract_workspace
from eyvan.artifacts.managed import (
    InvalidManagedArtifactURI,
    LocalManagedArtifactStore,
    ManagedArtifactConflictError,
    ManagedArtifactVersionMismatchError,
)
from eyvan.records import (
    CallableExecution,
    CapacityClass,
    CommandExecution,
    WorkloadDefinition,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.sdk.client.callables import _MAX_CACHED_TERMINAL_RESULT_URIS, _SdkJobBackend
from eyvan.sdk.client.jobs import CpuConfig, GpuConfig, TpuConfig, with_reclaim_options
from eyvan.sdk.job_receipt import JobTerminalOutput

_EYVAN_ROOT = Path(__file__).resolve().parents[1]


def _run_python(code: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = {
        **os.environ,
        "ENABLE_DISTRIBUTED_INIT": "0",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": str(_EYVAN_ROOT),
        **(env or {}),
    }
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=merged_env)


@pytest.mark.fast
def test_cli_help_uses_lazy_loading_and_avoids_heavy_imports() -> None:
    """``eyvan --help`` must stay lazy and never eagerly import heavy SDK/command modules."""

    probe = (
        "import json, sys\n"
        "from click.testing import CliRunner\n"
        "from eyvan.sdk.cli import main\n"
        "res = CliRunner().invoke(main, ['--help'])\n"
        "heavy = [\n"
        "    'httpx', 'yaml', 'pydantic', 'rich', 'cloudpickle', 'eyvan.records',\n"
        "    'eyvan.sdk.commands.head', 'eyvan.sdk.commands.workloads', 'eyvan.sdk.commands.soak',\n"
        "    'eyvan.sdk.commands.proof', 'eyvan.sdk.commands.doctor', 'eyvan.sdk.commands.gcp',\n"
        "]\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "print(json.dumps({'exit_code': res.exit_code, 'len': len(res.output), 'loaded': loaded}))\n"
    )
    proc = _run_python(probe)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["exit_code"] == 0
    assert data["len"] > 2000
    assert data["loaded"] == [], f"heavy modules imported during eyvan --help: {data['loaded']}"


@pytest.mark.fast
def test_sdk_public_api_import_stays_lazy() -> None:
    """Importing top-level SDK primitives must not eagerly load httpx, records, or cloudpickle."""

    probe = (
        "import json, sys\n"
        "from eyvan import CpuConfig, EyvanJob, GpuConfig, TpuConfig, execute, init\n"
        "heavy = ['httpx', 'yaml', 'pydantic', 'rich', 'cloudpickle', 'eyvan.records', 'eyvan.artifacts']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded, 'names': [CpuConfig.__name__, GpuConfig.__name__, TpuConfig.__name__]}))\n"
    )
    proc = _run_python(probe)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["loaded"] == [], f"heavy modules imported on SDK API import: {data['loaded']}"
    assert data["names"] == ["CpuConfig", "GpuConfig", "TpuConfig"]


@pytest.mark.fast
def test_subcommand_help_does_not_import_unrelated_command_modules() -> None:
    """``eyvan doctor --help`` and ``eyvan workload --help`` load only their own command modules."""

    for subcommand, forbidden in (
        ("doctor", ("eyvan.sdk.commands.head", "eyvan.sdk.commands.soak", "eyvan.sdk.commands.workloads")),
        ("workload", ("eyvan.sdk.commands.head", "eyvan.sdk.commands.soak", "eyvan.sdk.commands.doctor")),
    ):
        probe = (
            "import json, sys\n"
            "from click.testing import CliRunner\n"
            "from eyvan.sdk.cli import main\n"
            f"res = CliRunner().invoke(main, [{subcommand!r}, '--help'])\n"
            f"loaded = [m for m in {list(forbidden)!r} if m in sys.modules]\n"
            "print(json.dumps({'exit_code': res.exit_code, 'len': len(res.output), 'loaded': loaded}))\n"
        )
        proc = _run_python(probe)
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["exit_code"] == 0
        assert data["len"] > 200
        assert data["loaded"] == [], f"{subcommand} --help imported unrelated modules: {data['loaded']}"


@pytest.mark.fast
def test_lazy_cli_command_map_loads_all_registered_commands_and_matches_help() -> None:
    """Every lazy command entry resolves cleanly and matches the real Click command's short help."""

    from eyvan.sdk.cli import _COMMANDS, main

    ctx = click.Context(main)
    listed = main.list_commands(ctx)
    assert len(listed) >= 60
    assert set(_COMMANDS).issubset(set(listed))
    lazy_res = CliRunner().invoke(main, ["--help"])
    assert lazy_res.exit_code == 0
    for name in _COMMANDS:
        assert name in main.commands
        command = main.get_command(ctx, name)
        assert isinstance(command, click.Command), f"command {name!r} failed to load"
        assert main.commands[name] is command
        real_help = command.get_short_help_str(limit=200)
        assert real_help, f"command {name!r} has empty help"
    eager_res = CliRunner().invoke(main, ["--help"])
    assert eager_res.exit_code == 0
    assert lazy_res.output == eager_res.output
    for name in ("doctor", "workload", "run", "up", "down", "head", "soak", "proof", "storage", "artifacts"):
        assert f"  {name} " in eager_res.output


@pytest.mark.fast
def test_accelerator_config_hierarchy_and_positional_contract() -> None:
    """Consolidated accelerator configs preserve positional signatures, defaults, and disjoint types."""

    tpu = TpuConfig("v5p-512", 2, 7)
    assert (tpu.type, tpu.pods, tpu.max_retries) == ("v5p-512", 2, 7)
    assert tpu.capacity_class is CapacityClass.SPOT
    assert tpu.capacity_class_explicit is False

    updated = with_reclaim_options(tpu, reclaim_policy="stop", reclaim_grace_seconds=120)
    assert isinstance(updated, TpuConfig)
    assert updated.reclaim_policy == "stop"
    assert updated.reclaim_grace_seconds == 120
    assert updated.capacity_class_explicit is False

    gpu = GpuConfig("nvidia-h100-80gb")
    cpu = CpuConfig()
    assert gpu.capacity_class is CapacityClass.ON_DEMAND
    assert cpu.capacity_class is CapacityClass.ON_DEMAND
    assert cpu.type == "cpu"
    assert not isinstance(cpu, GpuConfig)
    assert not isinstance(gpu, TpuConfig)


@pytest.mark.fast
def test_workspace_pack_extract_determinism_and_security_guards(tmp_path: Path) -> None:
    """Fast workspace pack/extract stays deterministic, prunes secrets, and rejects unsafe tarballs."""

    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")
    script = src / "run.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)
    # Decoys that must be pruned without leaking into the archive.
    (src / ".env").write_text("SECRET=synthetic-placeholder\n", encoding="utf-8")
    (src / "private.pem").write_text("synthetic-key\n", encoding="utf-8")
    (src / ".venv" / "lib").mkdir(parents=True)
    (src / ".venv" / "lib" / "junk.py").write_text("x = 1\n", encoding="utf-8")
    os.symlink(src / "pkg" / "mod.py", src / "link.py")

    first = build_workspace(src, respect_gitignore=False)
    second = build_workspace(src, respect_gitignore=False)
    assert first.payload == second.payload
    assert first.sha256 == second.sha256 == hashlib.sha256(first.payload).hexdigest()
    assert first.file_count == 2

    # Early max_bytes abort triggers cleanly.
    with pytest.raises(WorkspaceError, match=r"above the .* limit"):
        build_workspace(src, max_bytes=32, respect_gitignore=False)

    out = tmp_path / "extracted"
    assert extract_workspace(first.payload, out) == 2
    assert (out / "pkg" / "mod.py").read_text(encoding="utf-8") == "VALUE = 42\n"
    assert (out / "run.sh").stat().st_mode & 0o111
    assert not (out / ".env").exists()
    assert not (out / "private.pem").exists()
    assert not (out / ".venv").exists()
    assert not (out / "link.py").exists()

    # Non-empty destination must be rejected.
    with pytest.raises(WorkspaceError, match="not empty"):
        extract_workspace(first.payload, out)

    # Path traversal and symlink tarballs must be rejected.
    for bad_member in ("../escape.txt", "/etc/passwd"):
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tf:
            info = tarfile.TarInfo(name=bad_member)
            info.size = 2
            tf.addfile(info, io.BytesIO(b"hi"))
        with pytest.raises(WorkspaceError):
            extract_workspace(buf.getvalue(), tmp_path / f"bad-{abs(hash(bad_member))}")

    sym_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=sym_buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tf:
        info = tarfile.TarInfo(name="sym")
        info.type = tarfile.SYMTYPE
        info.linkname = "/tmp"
        tf.addfile(info)
    with pytest.raises(WorkspaceError, match="link"):
        extract_workspace(sym_buf.getvalue(), tmp_path / "bad-sym")


@pytest.mark.fast
def test_managed_artifact_store_digest_tenancy_and_uri_invariants(tmp_path: Path) -> None:
    """Managed artifacts preserve content-addressed digest verification, generation CAS, and tenant isolation."""

    store = LocalManagedArtifactStore(tmp_path / "artifacts")
    payload = b"eyvan-artifact-bytes" * 100
    digest = hashlib.sha256(payload).hexdigest()
    uri = f"eyvan://callables/{digest}"

    stored = store.put_versioned(uri, payload, org_id="org-a", project_id="proj-a")
    assert stored.created is True
    assert stored.metadata.uri == uri
    assert stored.metadata.sha256 == digest

    # Idempotent replay returns created=False with the same object version.
    replayed = store.put_versioned(uri, payload, org_id="org-a", project_id="proj-a")
    assert replayed.created is False
    assert replayed.metadata.object_version == stored.metadata.object_version

    # Exact-version read succeeds; stale object_version raises ManagedArtifactVersionMismatchError.
    read_back = store.get_versioned(
        uri, org_id="org-a", project_id="proj-a", object_version=stored.metadata.object_version
    )
    assert read_back.payload == payload
    with pytest.raises(ManagedArtifactVersionMismatchError):
        store.get_versioned(uri, org_id="org-a", project_id="proj-a", object_version="local:0:0:0")

    # Cross-tenant read must not see another tenant's object.
    with pytest.raises(FileNotFoundError):
        store.get_versioned(uri, org_id="org-b", project_id="proj-b")

    # Conflicting result overwrite must be rejected.
    result_uri = "eyvan://results/res-conflict-1"
    store.put_versioned(result_uri, b"first", org_id="org-a", project_id="proj-a")
    with pytest.raises(ManagedArtifactConflictError):
        store.put_versioned(result_uri, b"second", org_id="org-a", project_id="proj-a")

    # Wrong digest must be rejected on content-addressed write.
    bad_uri = f"eyvan://callables/{'0' * 64}"
    with pytest.raises(ValueError, match="content-addressed URI"):
        store.put_versioned(bad_uri, payload, org_id="org-a", project_id="proj-a")

    # Invalid URI format must be rejected.
    with pytest.raises(InvalidManagedArtifactURI):
        store.get_versioned("eyvan://callables/../escape", org_id="org-a", project_id="proj-a")


@pytest.mark.fast
def test_region_guard_standalone_import_and_cross_region_ban() -> None:
    """``eyvan/storage/_region_guard.py`` loads standalone (stdlib-only) and enforces cross-region BAN."""

    guard_path = _EYVAN_ROOT / "eyvan" / "storage" / "_region_guard.py"
    spec = importlib.util.spec_from_file_location("eyvan_region_guard_standalone_test", guard_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        same_region = module.BucketLocation(bucket="bucket-same", location="US-CENTRAL1", location_type="region")
        other_region = module.BucketLocation(bucket="bucket-remote", location="EUROPE-WEST4", location_type="region")
        ok = module.check_gcs_uri_locality(
            "gs://bucket-same/ckpt/step-1", host_region="us-central1", operation="read", bucket_location=same_region
        )
        assert ok.allowed is True
        bad = module.check_gcs_uri_locality(
            "gs://bucket-remote/ckpt/step-1", host_region="us-central1", operation="read", bucket_location=other_region
        )
        assert bad.allowed is False

        with module.cross_region_guard(host_region="us-central1", mode="ban"):
            assert module.is_cross_region_guard_active() is True
            assert module.enforce_gcs_access("gs://bucket-same/ckpt/step-1", bucket_location=same_region).allowed is True
            with pytest.raises(module.CrossRegionTransferError):
                module.enforce_gcs_access("gs://bucket-remote/ckpt/step-1", bucket_location=other_region)
        assert module.is_cross_region_guard_active() is False
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.fast
def test_access_logging_redacts_secrets_and_cursors() -> None:
    """Access-log redaction scrubs credentials and resumable cursors while preserving safe query params."""

    target = "/api/v1/workloads/wl-1/log-page?after=cur-secret-9&token=tok-placeholder&limit=200"
    redacted = redact_request_target(target)
    assert "cur-secret-9" not in redacted
    assert "tok-placeholder" not in redacted
    assert "after=REDACTED" in redacted
    assert "token=REDACTED" in redacted
    assert "limit=200" in redacted

    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/1.1" %s',
        args=("192.0.2.10:443", "GET", target, 200),
        exc_info=None,
    )
    assert QueryRedactionFilter().filter(record) is True
    rendered = record.getMessage()
    assert "cur-secret-9" not in rendered
    assert "tok-placeholder" not in rendered


@pytest.mark.fast
def test_bounded_terminal_result_uri_cache_and_atomic_write_cleanup(tmp_path: Path) -> None:
    """In-memory terminal result URI cache stays strictly bounded and atomic writes leave no temp files."""

    backend = _SdkJobBackend(
        client=None, terminal_output=JobTerminalOutput(writer=lambda _: None), queue_admission_recorder=None
    )  # type: ignore[arg-type]
    total_jobs = _MAX_CACHED_TERMINAL_RESULT_URIS + 128
    for idx in range(total_jobs):
        wl = WorkloadRecord(
            id=f"wl-churn-{idx}",
            org_id="org-1",
            project_id="proj-1",
            created_by="tester",
            state=WorkloadState.SUCCEEDED,
            spec=WorkloadDefinition(
                name=f"job-{idx}",
                execution=CallableExecution(
                    artifact_uri=f"eyvan://callables/{'a' * 64}",
                    sha256="a" * 64,
                    python="3.11",
                    result_uri=f"eyvan://results/res-{idx}",
                ),
            ),
        )
        backend._record_terminal_result_uri(wl)
    assert len(backend._terminal_result_uris) == _MAX_CACHED_TERMINAL_RESULT_URIS
    assert backend.consume_terminal_result_uri(f"wl-churn-{total_jobs - 1}") == f"eyvan://results/res-{total_jobs - 1}"

    # Failed/non-succeeded workloads evict any stale entry.
    failed = WorkloadRecord(
        id=f"wl-churn-{total_jobs - 2}",
        org_id="org-1",
        project_id="proj-1",
        created_by="tester",
        state=WorkloadState.FAILED,
        spec=WorkloadDefinition(name="failed", execution=CommandExecution(command="false")),
    )
    backend._record_terminal_result_uri(failed)
    assert failed.id not in backend._terminal_result_uris

    # Atomic owner-only writes leave zero temp files and enforce 0600 permissions.
    target = tmp_path / "secure" / "state.json"
    atomic_write_text(target, '{"ok": true}\n', mode=0o600)
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in target.parent.iterdir()] == ["state.json"]


@pytest.mark.fast
def test_region_guard_location_cache_is_bounded_and_evicts_oldest() -> None:
    """Bucket location cache stays strictly bounded across arbitrary bucket churn."""
    from eyvan.storage import _region_guard as rg

    rg.clear_bucket_location_cache()
    try:
        cap = rg._MAX_LOCATION_CACHE_SIZE
        total = cap + 64
        for idx in range(total):
            rg.prime_bucket_location_cache(
                rg.BucketLocation(bucket=f"bucket-churn-{idx}", location="US-CENTRAL1", location_type="region")
            )
        assert len(rg._LOCATION_CACHE) == cap
        assert "bucket-churn-0" not in rg._LOCATION_CACHE
        assert f"bucket-churn-{total - 1}" in rg._LOCATION_CACHE
    finally:
        rg.clear_bucket_location_cache()
        assert len(rg._LOCATION_CACHE) == 0


@pytest.mark.fast
def test_command_service_exports_and_cli_help_param_contracts() -> None:
    """Public command service exports and curated CLI help/param names are preserved."""
    from eyvan.sdk.cli import main
    from eyvan.sdk.commands import query as query_mod
    from eyvan.sdk.commands import services as services_mod

    assert "QueryCommandService" in query_mod.__all__
    assert "ServiceCommandService" in services_mod.__all__
    assert hasattr(query_mod, "QueryCommandService")
    assert hasattr(services_mod, "ServiceCommandService")

    def _resolve(*path: str) -> click.Command:
        cmd: click.Command = main
        for part in path:
            assert isinstance(cmd, click.Group)
            ctx = click.Context(cmd)
            nxt = cmd.get_command(ctx, part)
            assert nxt is not None, f"missing command {path}"
            cmd = nxt
        return cmd

    assert _resolve("users", "me").help == "Show who this CLI is signed in as."
    assert "Disable an account" in (_resolve("users", "disable").help or "")
    assert "Re-enable" in (_resolve("users", "enable").help or "")
    assert "Revoke" in (_resolve("users", "revoke-invite").help or "")
    assert "Revoke" in (_resolve("tokens", "revoke").help or "")
    assert (_resolve("assistant", "providers", "remove").help or "").startswith("Remove a provider")
    assert (_resolve("assistant", "chats", "delete").help or "").startswith("Delete one of your chats")
    assert "an organization" in (_resolve("org", "create").help or "")

    stop_cmd = _resolve("research", "stop")
    reason_params = [p for p in stop_cmd.params if "--reason" in p.opts]
    assert len(reason_params) == 1
    assert reason_params[0].name == "reason"
