# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end and unit tests for the Google Colab CLI backend and GPU config updates."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from eyvan import COLAB_GPUS, COLAB_TPUS, ColabAccelerator, ColabConfig, GpuConfig, execute
from eyvan.artifacts import LocalArtifactStore
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    ExecutionWorkloadStatus,
    MutationContext,
    StaleMutationError,
    backend_capabilities,
    canonical_execution_backend,
    capacity_backend_agent_family,
)
from eyvan.capacity.drivers.colab import ColabCapacityDriver
from eyvan.capacity.drivers.registry import DEFAULT_CAPACITY_BACKENDS
from eyvan.capacity.fleet_config import EyvanFleetConfig
from eyvan.capacity.fleet_state import FleetStateStore, LocalBackend
from eyvan.capacity.providers.colab.cli import (
    ColabCliError,
    ColabCliRuntime,
    ColabCommandResult,
    classify_colab_error,
    format_colab_endpoint,
    normalize_colab_accelerator,
    parse_colab_endpoint,
    validate_colab_packages,
    validate_colab_remote_path,
    validate_colab_session_name,
)
from eyvan.capacity.providers.colab.runner import ensure_colab_python_env
from eyvan.config import EyvanSettings
from eyvan.records import CapacityClass, WorkloadState
from eyvan.sdk.client.jobs import EyvanJobError, is_driver_580_unsupported_gpu, placement_error_labels
from eyvan.sdk.colab import _ACTIVE_EPHEMERAL_SESSIONS, DirectColabJobBackend, submit_direct_colab_callable
from eyvan.sdk.execution import ExecutionContext
from eyvan.worker.runtime.callable_protocol import dump_callable, load_result
from eyvan.worker.runtime.colab import (
    COLAB_STAGED_RUNNER_DIR,
    ColabExecutionDriver,
    rewrite_colab_staged_entrypoint,
)
from eyvan.worker.runtime.registry import (
    DEFAULT_EXECUTION_RUNTIMES,
    ExecutionDriverResolver,
    StructuredLogExecutionDriver,
)

_FAKE_COLAB_CLI_BODY = textwrap.dedent(
    """\
    import json
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path


    def _load_state(path: Path) -> dict:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {"sessions": {}, "events": []}


    def _save_state(path: Path, state: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)


    def _map_remote(session_root: Path, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return session_root / rel


    def main() -> int:
        argv = sys.argv[1:]
        auth = "oauth2"
        config_path = None
        i = 0
        while i < len(argv):
            if argv[i] == "--auth":
                auth = argv[i + 1]
                i += 2
            elif argv[i] == "--config":
                config_path = Path(argv[i + 1])
                i += 2
            else:
                break
        if config_path is None:
            sys.stderr.write("missing --config\\n")
            return 2
        rest = argv[i:]
        if not rest:
            sys.stderr.write("missing subcommand\\n")
            return 2

        cmd = rest[0]
        state = _load_state(config_path)
        fs_root = config_path.parent / "fake-fs"
        state["events"].append({"cmd": cmd, "auth": auth, "args": rest[1:]})

        def _extract_session(args: list[str]) -> tuple[str, list[str]]:
            out = []
            sess = None
            j = 0
            while j < len(args):
                if args[j] == "-s":
                    sess = args[j + 1]
                    j += 2
                else:
                    out.append(args[j])
                    j += 1
            if not sess:
                sys.stderr.write("missing -s session\\n")
                raise SystemExit(2)
            return sess, out

        if cmd == "new":
            sess, extra = _extract_session(rest[1:])
            accel_flag = extra[0] if extra else None
            accel_val = extra[1] if len(extra) > 1 else "cpu"
            sroot = fs_root / sess
            sroot.mkdir(parents=True, exist_ok=True)
            state["sessions"][sess] = {
                "auth": auth,
                "flag": accel_flag,
                "accelerator": accel_val,
                "root": str(sroot),
                "installed": [],
                "gcp_authed": False,
            }
            _save_state(config_path, state)
            print(f"created {sess}")
            return 0

        if cmd == "stop":
            sess, _ = _extract_session(rest[1:])
            if sess not in state["sessions"]:
                _save_state(config_path, state)
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            del state["sessions"][sess]
            _save_state(config_path, state)
            print(f"stopped {sess}")
            return 0

        if cmd == "auth":
            sess, _ = _extract_session(rest[1:])
            if sess not in state["sessions"]:
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            state["sessions"][sess]["gcp_authed"] = True
            _save_state(config_path, state)
            return 0

        if cmd == "install":
            sess, pkgs = _extract_session(rest[1:])
            if sess not in state["sessions"]:
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            state["sessions"][sess]["installed"].extend(pkgs)
            _save_state(config_path, state)
            return 0

        if cmd == "upload":
            sess, args = _extract_session(rest[1:])
            if sess not in state["sessions"]:
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            recursive = False
            if args and args[0] == "-r":
                recursive = True
                args = args[1:]
            src = Path(args[0])
            dst = _map_remote(Path(state["sessions"][sess]["root"]), args[1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if recursive and src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            _save_state(config_path, state)
            return 0

        if cmd == "download":
            sess, args = _extract_session(rest[1:])
            if sess not in state["sessions"]:
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            recursive = False
            if args and args[0] == "-r":
                recursive = True
                args = args[1:]
            src = _map_remote(Path(state["sessions"][sess]["root"]), args[0])
            dst = Path(args[1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if recursive and src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            _save_state(config_path, state)
            return 0

        if cmd == "ssh":
            sep = rest.index("--")
            sess, _ = _extract_session(rest[1:sep])
            if sess not in state["sessions"]:
                sys.stderr.write(f"session not found: {sess}\\n")
                return 1
            sroot = Path(state["sessions"][sess]["root"])
            _save_state(config_path, state)
            raw_cmd = rest[sep + 1 :]
            # Rewrite /tmp/eyvan paths to session-isolated root inside the fake runtime.
            rewritten = []
            for part in raw_cmd:
                if part == "python3":
                    rewritten.append(sys.executable)
                else:
                    rewritten.append(part.replace("/tmp/eyvan", str(sroot / "tmp" / "eyvan")))
            # Also fix paths inside spec.json if supervisor is launching
            if len(rewritten) >= 4 and rewritten[1].endswith("supervisor.py") and rewritten[2] == "launch":
                spec_path = Path(rewritten[3]) / "spec.json"
                if spec_path.is_file():
                    spec = json.loads(spec_path.read_text(encoding="utf-8"))
                    if isinstance(spec.get("cwd"), str):
                        spec["cwd"] = spec["cwd"].replace("/tmp/eyvan", str(sroot / "tmp" / "eyvan"))
                    if isinstance(spec.get("argv"), list):
                        spec["argv"] = [
                            str(a).replace("/tmp/eyvan", str(sroot / "tmp" / "eyvan")) for a in spec["argv"]
                        ]
                    if isinstance(spec.get("shell_command"), str):
                        sc = spec["shell_command"].replace("/tmp/eyvan", str(sroot / "tmp" / "eyvan"))
                        if sc.startswith("python3 "):
                            sc = sys.executable + sc[len("python3") :]
                        spec["shell_command"] = sc
                    if isinstance(spec.get("env"), dict):
                        spec["env"] = {
                            k: str(v).replace("/tmp/eyvan", str(sroot / "tmp" / "eyvan"))
                            for k, v in spec["env"].items()
                        }
                    spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
            proc = subprocess.run(rewritten, check=False)
            return int(proc.returncode)

        sys.stderr.write(f"unknown subcommand: {cmd}\\n")
        return 2


    if __name__ == "__main__":
        raise SystemExit(main())
    """
)


@pytest.fixture
def fake_colab_bin(tmp_path: Path) -> Path:
    """Create a real executable fake ``colab`` CLI backed by local session state."""

    script = tmp_path / "fake-colab"
    script.write_text(f"#!{sys.executable}\n{_FAKE_COLAB_CLI_BODY}", encoding="utf-8")
    script.chmod(0o755)
    return script


def _read_colab_state(state_dir: Path) -> dict:
    return json.loads((state_dir / "colab-sessions.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- config & API surface


@pytest.mark.fast
def test_colab_exports_stay_lazy_on_top_level_import() -> None:
    """Importing ColabConfig/COLAB_GPUS/COLAB_TPUS must not eagerly pull heavy packages."""

    probe = (
        "import json, sys\n"
        "from eyvan import COLAB_GPUS, COLAB_TPUS, ColabAccelerator, ColabConfig, execute\n"
        "heavy = ['httpx', 'yaml', 'pydantic', 'rich', 'cloudpickle', 'eyvan.records', 'eyvan.artifacts']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded, 'gpu': COLAB_GPUS.H100.value, 'tpu': COLAB_TPUS.V6E1.value}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "ENABLE_DISTRIBUTED_INIT": "0", "JAX_PLATFORMS": "cpu"},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["loaded"] == [], f"heavy modules loaded eagerly: {data['loaded']}"
    assert data["gpu"] == "H100"
    assert data["tpu"] == "v6e1"


@pytest.mark.fast
def test_colab_config_normalization_and_validation() -> None:
    cfg = ColabConfig(type=COLAB_GPUS.H100)
    assert cfg.type == "H100"
    assert cfg.pods == 1
    assert cfg.capacity_class is CapacityClass.SPOT
    assert cfg.teardown_on_exit is True
    assert placement_error_labels(cfg) == ("Colab", "ColabConfig")

    tpu_cfg = ColabConfig(type=COLAB_TPUS.V6E1, reuse_session="shared-tpu", auth="adc")
    assert tpu_cfg.type == "v6e1"
    assert tpu_cfg.reuse_session == "shared-tpu"
    assert tpu_cfg.teardown_on_exit is False
    assert tpu_cfg.auth == "adc"

    assert ColabConfig(type="colab-a100").type == "A100"
    assert ColabConfig(type="v5e-1").type == "v5e1"
    assert ColabConfig(type="cpu").type == "cpu"
    assert ColabConfig(type=ColabAccelerator.L4).type == "L4"

    with pytest.raises(ValueError, match="unsupported Colab accelerator"):
        ColabConfig(type="v5p-128")
    with pytest.raises(ValueError, match="multi-worker"):
        ColabConfig(type=COLAB_GPUS.H100, pods=2)
    with pytest.raises(ValueError, match="Colab session name"):
        ColabConfig(type=COLAB_GPUS.T4, reuse_session="-bad-flag")
    with pytest.raises(ValueError, match="Colab auth"):
        ColabConfig(type=COLAB_GPUS.T4, auth="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="poll_interval_s"):
        ColabConfig(type=COLAB_GPUS.T4, poll_interval_s=0)


@pytest.mark.fast
def test_gpu_config_vm_image_and_driver_580_classification() -> None:
    assert is_driver_580_unsupported_gpu("nvidia-tesla-p100") is True
    assert is_driver_580_unsupported_gpu("nvidia-tesla-v100") is True
    assert is_driver_580_unsupported_gpu("nvidia-tesla-k80") is True
    assert is_driver_580_unsupported_gpu("nvidia-tesla-p4") is True
    assert is_driver_580_unsupported_gpu("nvidia-tesla-m60") is True
    assert is_driver_580_unsupported_gpu("nvidia-tesla-t4") is False
    assert is_driver_580_unsupported_gpu("nvidia-l4") is False
    assert is_driver_580_unsupported_gpu("nvidia-tesla-a100") is False
    assert is_driver_580_unsupported_gpu("nvidia-h100-80gb") is False
    assert is_driver_580_unsupported_gpu("nvidia-b200") is False
    assert is_driver_580_unsupported_gpu("p4d.24xlarge") is False

    gpu = GpuConfig(type="nvidia-tesla-v100", vm_image="  projects/demo/global/images/nvidia-535  ")
    assert gpu.vm_image == "projects/demo/global/images/nvidia-535"

    with pytest.raises(ValueError, match="vm_image"):
        GpuConfig(type="nvidia-tesla-v100", vm_image="   ")
    with pytest.raises(ValueError, match="vm_image"):
        GpuConfig(type="nvidia-tesla-v100", vm_image="bad\nline")


# --------------------------------------------------------------------------- CLI wrapper & security


@pytest.mark.fast
def test_colab_cli_validators_and_error_classification() -> None:
    assert normalize_colab_accelerator("colab-h100") == ("H100", "gpu")
    assert normalize_colab_accelerator("colab_v5e1") == ("v5e1", "tpu")
    assert normalize_colab_accelerator("cpu") == ("cpu", "cpu")
    assert parse_colab_endpoint(format_colab_endpoint("sess_01.a-b")) == "sess_01.a-b"

    with pytest.raises(ValueError, match="Colab execution endpoint"):
        parse_colab_endpoint("http://example.invalid")
    with pytest.raises(ValueError, match="path segments"):
        parse_colab_endpoint("colab://sess/extra")
    with pytest.raises(ValueError, match="Colab session name"):
        validate_colab_session_name("--inject")
    with pytest.raises(ValueError, match="traversal"):
        validate_colab_remote_path("/tmp/eyvan/../etc/passwd")
    with pytest.raises(ValueError, match="absolute POSIX"):
        validate_colab_remote_path("relative/path")
    with pytest.raises(ValueError, match="CLI option injection"):
        validate_colab_packages(["numpy", "--index-url=https://evil.invalid"])

    assert classify_colab_error("User is not logged in. Run `colab login`.") is CapacityProviderFailureCode.CONFIGURATION
    assert classify_colab_error("Compute unit quota exceeded") is CapacityProviderFailureCode.QUOTA_EXCEEDED
    assert (
        classify_colab_error("Cannot connect to GPU backend: no GPU available") is CapacityProviderFailureCode.STOCKOUT
    )
    assert classify_colab_error("Runtime disconnected: session not found") is CapacityProviderFailureCode.PREEMPTED
    assert (
        classify_colab_error("503 Service Temporarily Unavailable") is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
    )
    assert classify_colab_error("unexpected failure") is CapacityProviderFailureCode.PROVIDER_ERROR


@pytest.mark.fast
def test_colab_cli_runtime_builds_isolated_args_and_handles_missing_binary(tmp_path: Path) -> None:
    seen: list[tuple[str, ...]] = []

    class _Recorder:
        def run(self, args, *, timeout_s=None, input_text=None) -> ColabCommandResult:
            del timeout_s, input_text
            cmd = tuple(args)
            seen.append(cmd)
            return ColabCommandResult(args=cmd, returncode=0, stdout="", stderr="")

    rt = ColabCliRuntime(colab_bin="/usr/bin/colab", auth="adc", state_dir=tmp_path / "iso", runner=_Recorder())
    rt.new_session("s-gpu", accelerator=COLAB_GPUS.H100)
    rt.new_session("s-tpu", accelerator=COLAB_TPUS.V6E1)
    rt.new_session("s-cpu", accelerator=ColabAccelerator.CPU)
    rt.install_packages("s-gpu", ["numpy>=2.0", "einops"])
    rt.stop_session("s-gpu")

    expected_cfg = str(tmp_path / "iso" / "colab-sessions.json")
    assert seen[0] == (
        "/usr/bin/colab",
        "--auth",
        "adc",
        "--config",
        expected_cfg,
        "new",
        "-s",
        "s-gpu",
        "--gpu",
        "H100",
    )
    assert seen[1] == (
        "/usr/bin/colab",
        "--auth",
        "adc",
        "--config",
        expected_cfg,
        "new",
        "-s",
        "s-tpu",
        "--tpu",
        "v6e1",
    )
    assert seen[2] == ("/usr/bin/colab", "--auth", "adc", "--config", expected_cfg, "new", "-s", "s-cpu")
    assert seen[3] == (
        "/usr/bin/colab",
        "--auth",
        "adc",
        "--config",
        expected_cfg,
        "install",
        "-s",
        "s-gpu",
        "numpy>=2.0",
        "einops",
    )
    assert seen[4] == ("/usr/bin/colab", "--auth", "adc", "--config", expected_cfg, "stop", "-s", "s-gpu")

    missing_rt = ColabCliRuntime(colab_bin=str(tmp_path / "definitely-missing-colab"), state_dir=tmp_path / "m")
    with pytest.raises(CapacityProviderError, match="google-colab-cli") as exc_info:
        missing_rt.new_session("s1", accelerator=COLAB_GPUS.T4)
    assert exc_info.value.code is CapacityProviderFailureCode.CONFIGURATION

    class _FailingRunner:
        def run(self, args, *, timeout_s=None, input_text=None) -> ColabCommandResult:
            del timeout_s, input_text
            return ColabCommandResult(args=tuple(args), returncode=1, stdout="", stderr="Compute unit quota exceeded")

    fail_rt = ColabCliRuntime(colab_bin="/usr/bin/colab", state_dir=tmp_path / "f", runner=_FailingRunner())
    with pytest.raises(ColabCliError) as cli_err:
        fail_rt.new_session("s-quota", accelerator=COLAB_GPUS.H100)
    assert cli_err.value.code is CapacityProviderFailureCode.QUOTA_EXCEEDED
    assert cli_err.value.returncode == 1
    assert "quota exceeded" in cli_err.value.stderr.lower()


@pytest.mark.fast
def test_colab_python_env_mismatch_and_venv_provisioning(tmp_path: Path) -> None:
    commands: list[tuple[str, ...]] = []

    class _MismatchRunner:
        def run(self, args, *, timeout_s=None, input_text=None) -> ColabCommandResult:
            del timeout_s, input_text
            cmd = tuple(args)
            commands.append(cmd)
            if "import importlib.util" in " ".join(cmd):
                payload = json.dumps({"exe": "/usr/bin/python3", "py": "3.11", "cloudpickle": True, "uv": "/usr/bin/uv"})
                return ColabCommandResult(args=cmd, returncode=0, stdout=payload + "\n", stderr="")
            return ColabCommandResult(args=cmd, returncode=0, stdout="/tmp/eyvan/venvs/py3.13/bin/python\n", stderr="")

    rt = ColabCliRuntime(colab_bin="colab", state_dir=tmp_path, runner=_MismatchRunner())
    with pytest.raises(RuntimeError, match="match_python_version=True"):
        ensure_colab_python_env(rt, "s1", target_python="3.13", match_python_version=False)

    py_path = ensure_colab_python_env(
        rt,
        "s1",
        target_python="3.13",
        dependencies=("einops",),
        match_python_version=True,
    )
    assert py_path == "/tmp/eyvan/venvs/py3.13/bin/python"
    script_arg = commands[-1][-1]
    assert "uv venv --python 3.13 /tmp/eyvan/venvs/py3.13" in script_arg
    assert "cloudpickle" in script_arg
    assert "einops" in script_arg


# --------------------------------------------------------------------------- Phase 1 direct SDK E2E


@pytest.mark.fast
def test_direct_colab_execute_sync_async_and_teardown(fake_colab_bin: Path, tmp_path: Path) -> None:
    """Zero-control-plane @execute(ColabConfig(...)) executes real callables and tears down cleanly."""

    state_dir = tmp_path / "colab-state"

    @execute(
        ColabConfig(
            type=COLAB_GPUS.H100,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            dependencies=("einops>=0.8",),
            gcp_auth=True,
            setup="echo setup-marker-ok",
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    def compute(a: int, b: int) -> dict[str, object]:
        print(f"computing {a} + {b}")
        return {"sum": a + b, "session": os.environ.get("EYVAN_COLAB_SESSION")}

    job = compute.submit(19, 23)
    result = job.result(timeout=30.0)
    assert result["sum"] == 42
    assert isinstance(result["session"], str) and result["session"].startswith("eyvan-")
    assert "computing 19 + 23" in job.logs()
    assert "setup-marker-ok" in job.logs()
    assert job.status() is WorkloadState.SUCCEEDED

    state = _read_colab_state(state_dir)
    assert state["sessions"] == {}, "ephemeral Colab session must be stopped after completion"
    cmds = [e["cmd"] for e in state["events"]]
    assert "new" in cmds
    assert "auth" in cmds
    assert "install" in cmds
    assert "stop" in cmds
    new_event = next(e for e in state["events"] if e["cmd"] == "new")
    assert ["--gpu", "H100"] == new_event["args"][-2:]

    @execute(
        ColabConfig(
            type=COLAB_TPUS.V6E1,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    async def async_double(n: int) -> int:
        return n * 2

    assert async_double(21) == 42
    state_after = _read_colab_state(state_dir)
    assert state_after["sessions"] == {}
    tpu_new = [e for e in state_after["events"] if e["cmd"] == "new"][-1]
    assert ["--tpu", "v6e1"] == tpu_new["args"][-2:]


@pytest.mark.fast
def test_direct_colab_ships_workspace_and_propagates_remote_exceptions(fake_colab_bin: Path, tmp_path: Path) -> None:
    state_dir = tmp_path / "ws-state"
    ws_dir = tmp_path / "my_workspace"
    ws_dir.mkdir()
    (ws_dir / "colab_helper_mod.py").write_text("FACTOR = 7\n", encoding="utf-8")

    @execute(
        ColabConfig(
            type=COLAB_GPUS.L4,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            poll_interval_s=0.05,
        ),
        workspace=ws_dir,
    )
    def use_workspace(x: int) -> int:
        import colab_helper_mod

        return x * colab_helper_mod.FACTOR

    assert use_workspace(6) == 42
    assert _read_colab_state(state_dir)["sessions"] == {}

    @execute(
        ColabConfig(
            type=COLAB_GPUS.T4,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    def fail_loud() -> int:
        print("about-to-fail")
        raise ValueError("kaboom from colab")

    failing_job = fail_loud.submit()
    with pytest.raises(EyvanJobError, match="ValueError: kaboom from colab"):
        failing_job.result(timeout=30.0)
    assert "about-to-fail" in failing_job.logs()
    assert failing_job.status() is WorkloadState.FAILED
    assert _read_colab_state(state_dir)["sessions"] == {}


@pytest.mark.fast
def test_direct_colab_reuse_session_and_cancel_and_bounded_churn(fake_colab_bin: Path, tmp_path: Path) -> None:
    state_dir = tmp_path / "reuse-state"

    @execute(
        ColabConfig(
            type=COLAB_GPUS.A100,
            reuse_session="persistent-a100",
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    def ping(val: int) -> int:
        return val + 1

    assert ping(1) == 2
    assert ping(2) == 3
    state = _read_colab_state(state_dir)
    assert "persistent-a100" in state["sessions"]
    assert sum(1 for e in state["events"] if e["cmd"] == "new") == 1
    assert sum(1 for e in state["events"] if e["cmd"] == "stop") == 0

    # Cleanup persistent session manually to leave state clean
    ColabCliRuntime(colab_bin=str(fake_colab_bin), state_dir=state_dir).stop_session("persistent-a100")
    assert _read_colab_state(state_dir)["sessions"] == {}

    # Cancellation stops both child process and ephemeral session.
    @execute(
        ColabConfig(
            type=COLAB_GPUS.T4,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    def slow_job() -> int:
        time.sleep(30)
        return 0

    job = slow_job.submit()
    cancelled = job.cancel()
    assert cancelled.state is WorkloadState.CANCELLED
    assert job.status() is WorkloadState.CANCELLED
    assert _read_colab_state(state_dir)["sessions"] == {}

    # Bounded finished-job cache and zero leaked active ephemeral sessions across churn.
    bounded = DirectColabJobBackend(max_finished_jobs=3)
    cfg = ColabConfig(
        type=ColabAccelerator.CPU,
        colab_bin=str(fake_colab_bin),
        state_dir=str(state_dir),
        poll_interval_s=0.05,
    )
    for idx in range(7):
        art = dump_callable(lambda v=idx: v * 10)
        h = submit_direct_colab_callable(config=cfg, callable_name=f"churn_{idx}", artifact=art, backend=bounded)
        assert h.result(timeout=30.0) == idx * 10
    assert bounded.active_count == 0
    assert bounded.finished_count == 3
    assert _read_colab_state(state_dir)["sessions"] == {}
    assert not _ACTIVE_EPHEMERAL_SESSIONS
    bounded.close()


@pytest.mark.fast
def test_colab_config_with_explicit_fleet_routes_to_control_plane_submitter(tmp_path: Path) -> None:
    submitted: list[object] = []

    class _Submitter:
        def submit_callable(self, request: object) -> object:
            submitted.append(request)
            return request

    ctx = ExecutionContext(
        org_id="acme",
        project_id="research",
        fleet="colab-fleet",
        artifact_store=LocalArtifactStore(tmp_path),
        submitter=_Submitter(),  # type: ignore[arg-type]
    )

    @execute(ColabConfig(type=COLAB_GPUS.A100), fleet="colab-fleet", context=ctx, workspace=False)
    def train() -> int:
        return 7

    req = train.submit()
    assert len(submitted) == 1
    assert req.fleet == "colab-fleet"
    assert req.tpu.type == "A100"


# --------------------------------------------------------------------------- Phase 2 fleet drivers & config


def _ctx(key: str, *, generation: int = 1, token: str = "tok-1") -> MutationContext:
    return MutationContext(idempotency_key=key, generation=generation, fencing_token=token)


@pytest.mark.fast
def test_colab_capacity_driver_fenced_lifecycle_and_reconcile(fake_colab_bin: Path, tmp_path: Path) -> None:
    assert canonical_execution_backend("colab") == "colab-cli"
    assert capacity_backend_agent_family("colab-cli") == "colab"
    assert backend_capabilities("colab").multi_worker_cells is False
    assert backend_capabilities("colab").max_workers_per_cell == 1

    state_store = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    colab_dir = tmp_path / "colab-driver-state"
    created = DEFAULT_CAPACITY_BACKENDS.create(
        "colab", state=state_store, settings=EyvanSettings(capacity_backend="colab")
    )
    assert isinstance(created, ColabCapacityDriver)

    driver = ColabCapacityDriver(
        state_store,
        colab_bin=str(fake_colab_bin),
        auth="oauth2",
        state_dir=colab_dir,
    )
    caps = driver.capabilities()
    assert caps.provider == "colab"
    assert caps.executor == "colab-cli"
    assert caps.max_gang_replicas == 1
    assert "H100" in caps.accelerator_types
    assert "v6e1" in caps.accelerator_types

    desired = {
        "provider": "colab",
        "capacity_backend": "colab",
        "executor": "colab-cli",
        "accelerator_type": "H100",
        "capacity_class": "spot",
        "region": "colab",
    }
    obs = driver.apply_capacity("cell-colab-1", desired, _ctx("apply-1", generation=1, token="tok-1"))
    assert obs.state is CapacityStatus.HEALTHY
    assert obs.execution_endpoint is not None and obs.execution_endpoint.startswith("colab://eyv-")
    session_1 = obs.metadata["colab_session"]
    assert isinstance(session_1, str)

    # Idempotent replay does not allocate a second session.
    obs_replay = driver.apply_capacity("cell-colab-1", desired, _ctx("apply-1", generation=1, token="tok-1"))
    assert obs_replay.metadata["colab_session"] == session_1
    assert sum(1 for e in _read_colab_state(colab_dir)["events"] if e["cmd"] == "new") == 1

    # Stale generation / fencing token rejected BEFORE touching the CLI.
    with pytest.raises(StaleMutationError):
        driver.apply_capacity("cell-colab-1", desired, _ctx("apply-stale", generation=1, token="wrong-tok"))
    with pytest.raises(StaleMutationError):
        driver.release("cell-colab-1", _ctx("rel-stale", generation=1, token="wrong-tok"))

    # Live observation reports HEALTHY.
    live_obs = driver.observe("cell-colab-1")
    assert live_obs.state is CapacityStatus.HEALTHY
    assert live_obs.execution_endpoint == obs.execution_endpoint

    # External preemption detected by observe() and healed by reconcile().
    ColabCliRuntime(colab_bin=str(fake_colab_bin), state_dir=colab_dir).stop_session(session_1)
    dead_obs = driver.observe("cell-colab-1")
    assert dead_obs.state is CapacityStatus.NEEDS_RECREATE
    assert dead_obs.failure_code is CapacityProviderFailureCode.PREEMPTED

    healed = driver.reconcile("cell-colab-1", _ctx("reconcile-1", generation=2, token="tok-2"))
    assert healed.state is CapacityStatus.HEALTHY
    session_2 = healed.metadata["colab_session"]
    assert session_2 != session_1
    assert session_2 in _read_colab_state(colab_dir)["sessions"]

    # Drain and release stop the Colab runtime cleanly.
    drained = driver.drain("cell-colab-1", _ctx("drain-1", generation=2, token="tok-2"))
    assert drained.state is CapacityStatus.DRAINING
    released = driver.release("cell-colab-1", _ctx("release-1", generation=2, token="tok-2"))
    assert released.state is CapacityStatus.RELEASED
    assert _read_colab_state(colab_dir)["sessions"] == {}


@pytest.mark.fast
def test_colab_execution_driver_via_resolver_lifecycle_and_reclaim(fake_colab_bin: Path, tmp_path: Path) -> None:
    assert "colab-cli" in DEFAULT_EXECUTION_RUNTIMES.names()

    colab_dir = tmp_path / "exec-colab-state"
    exec_state_dir = tmp_path / "exec-records"
    fleet_state = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    cap_driver = ColabCapacityDriver(fleet_state, colab_bin=str(fake_colab_bin), state_dir=colab_dir)
    obs = cap_driver.apply_capacity(
        "cell-exec-1",
        {
            "provider": "colab",
            "capacity_backend": "colab",
            "executor": "colab-cli",
            "accelerator_type": "T4",
            "capacity_class": "spot",
            "region": "colab",
        },
        _ctx("cap-1", generation=1, token="tok-1"),
    )

    resolver = ExecutionDriverResolver(backend="colab-cli", state_dir=exec_state_dir)
    exec_driver = resolver.resolve("cell-exec-1", obs)
    assert isinstance(exec_driver, ColabExecutionDriver)

    # Run a fast command to SUCCEEDED and read logs.
    rid = exec_driver.submit(
        {
            "entrypoint": "echo hello-colab-exec",
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "environment": {"MY_FLAG": "yes"},
            "metadata": {"eyvan_workload_id": "wl-1"},
        },
        _ctx("sub-1", generation=1, token="tok-1"),
    )
    deadline = time.monotonic() + 15.0
    status_obs = exec_driver.status(rid)
    while status_obs.status not in {ExecutionWorkloadStatus.SUCCEEDED, ExecutionWorkloadStatus.FAILED}:
        assert time.monotonic() < deadline, f"timed out waiting for job: {status_obs}"
        time.sleep(0.05)
        status_obs = exec_driver.status(rid)
    assert status_obs.status is ExecutionWorkloadStatus.SUCCEEDED
    assert "hello-colab-exec" in exec_driver.logs(rid)

    # Checkpoint hook submission succeeds under valid fence, rejects stale fence.
    with pytest.raises(StaleMutationError):
        exec_driver.checkpoint(
            rid, hook="echo ckpt", output_uri="gs://b/c", context=_ctx("ck-bad", generation=2, token="bad")
        )
    ck_rid = exec_driver.checkpoint(
        rid, hook="echo ckpt-done", output_uri="gs://b/c", context=_ctx("ck-1", generation=1, token="tok-1")
    )
    assert ck_rid == "ck-1"

    # Graceful SIGUSR1 reclaim writes receipt and completes cleanly (dash/POSIX SIGUSR1 safety).
    reclaim_cmd = (
        f'{sys.executable} -c "'
        "import json, os, signal, time; "
        "got = {'hit': False}; "
        "signal.signal(signal.SIGUSR1, lambda s, f: got.__setitem__('hit', True)); "
        "t0 = time.monotonic()\n"
        "while not got['hit'] and time.monotonic() - t0 < 15: time.sleep(0.05)\n"
        "p = os.environ['EYVAN_CHECKPOINT_RECEIPT_PATH']; "
        "open(p, 'w').write(json.dumps({'checkpoint_uri': 'gs://ckpt/reclaimed-1'}))"
        '"'
    )
    rid_reclaim = exec_driver.submit(
        {
            "entrypoint": reclaim_cmd,
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "wl-reclaim"},
        },
        _ctx("sub-reclaim", generation=1, token="tok-1"),
    )
    time.sleep(0.25)
    exec_driver.notify_reclaim(
        rid_reclaim,
        notice={"reason": "test-reclaim"},
        grace_s=30,
        context=_ctx("reclaim-1", generation=1, token="tok-1"),
    )
    deadline = time.monotonic() + 15.0
    while exec_driver.status(rid_reclaim).status is not ExecutionWorkloadStatus.SUCCEEDED:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert exec_driver.read_checkpoint_uri(rid_reclaim) == "gs://ckpt/reclaimed-1"

    # Preempting the underlying Colab session causes an active job to report LOST.
    rid_sleep = exec_driver.submit(
        {
            "entrypoint": f"{sys.executable} -c 'import time; time.sleep(30)'",
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "wl-preempt"},
        },
        _ctx("sub-preempt", generation=1, token="tok-1"),
    )
    exec_driver.retire(rid_sleep, _ctx("retire-sleep", generation=1, token="tok-1"))
    assert exec_driver.status(rid_sleep).status in {ExecutionWorkloadStatus.STOPPED, ExecutionWorkloadStatus.LOST}

    rid_lost = exec_driver.submit(
        {
            "entrypoint": f"{sys.executable} -c 'import time; time.sleep(10)'",
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "wl-lost"},
        },
        _ctx("sub-lost", generation=1, token="tok-1"),
    )
    # Terminate the underlying process first (so no orphan sleeps remain), then vanish the
    # Colab session before status() observes completion -> status() reports LOST.
    exec_driver.stop(rid_lost, _ctx("stop-before-preempt", generation=1, token="tok-1"))
    cap_driver.release("cell-exec-1", _ctx("rel-exec", generation=1, token="tok-1"))
    lost_obs = exec_driver.status(rid_lost)
    assert lost_obs.status is ExecutionWorkloadStatus.LOST
    assert "preempted" in lost_obs.message.lower() or "disconnected" in lost_obs.message.lower()
    resolver.close()
    assert _read_colab_state(colab_dir)["sessions"] == {}


@pytest.mark.fast
def test_fleet_config_supports_colab_backend_and_rejects_mismatches() -> None:
    cfg = EyvanFleetConfig.model_validate(
        {
            "name": "colab-dev",
            "provider": {"type": "colab", "region": "colab"},
            "executor": "colab-cli",
            "pools": {
                "h100": {
                    "kind": "gpu",
                    "accelerator_type": "H100",
                    "capacity_backend": "colab",
                    "capacity_class": "spot",
                    "resources": {"cpu": 12, "memory_gib": 80, "gpu": 1},
                    "min_cells": 0,
                    "max_cells": 2,
                },
                "v6e1": {
                    "kind": "tpu",
                    "accelerator_type": "v6e1",
                    "capacity_backend": "colab",
                    "capacity_class": "spot",
                    "resources": {"cpu": 8, "memory_gib": 32, "tpu": 1},
                    "min_cells": 0,
                    "max_cells": 1,
                },
            },
        }
    )
    payloads = {p["node_type"]: p for p in cfg.pool_payloads()}
    assert payloads["h100"]["capacity_backend"] == "colab"
    assert payloads["h100"]["executor"] == "colab-cli"
    assert payloads["h100"]["max_gang_replicas"] == 1
    assert payloads["v6e1"]["accelerator_type"] == "v6e1"

    with pytest.raises(ValueError, match="requires executor 'colab-cli'"):
        EyvanFleetConfig.model_validate(
            {
                "name": "colab-bad-exec",
                "provider": {"type": "colab", "region": "colab"},
                "executor": "eyvan-native",
                "pools": {
                    "t4": {
                        "kind": "gpu",
                        "accelerator_type": "T4",
                        "capacity_backend": "colab",
                        "resources": {"cpu": 4, "memory_gib": 16, "gpu": 1},
                    }
                },
            }
        )

    with pytest.raises(ValueError, match="requires capacity_backend 'colab'"):
        EyvanFleetConfig.model_validate(
            {
                "name": "local-bad-exec",
                "provider": {"type": "local", "region": "local"},
                "executor": "colab-cli",
                "pools": {
                    "cpu": {
                        "kind": "cpu",
                        "machine_type": "local",
                        "capacity_backend": "local",
                        "resources": {"cpu": 4, "memory_gib": 8},
                    }
                },
            }
        )

    with pytest.raises(ValueError, match="unsupported Colab accelerator"):
        EyvanFleetConfig.model_validate(
            {
                "name": "colab-bad-accel",
                "provider": {"type": "colab", "region": "colab"},
                "executor": "colab-cli",
                "pools": {
                    "bad": {
                        "kind": "gpu",
                        "accelerator_type": "nvidia-b200",
                        "capacity_backend": "colab",
                        "resources": {"cpu": 8, "memory_gib": 32, "gpu": 1},
                    }
                },
            }
        )


@pytest.mark.fast
def test_direct_colab_bash_setup_with_pipefail_and_venv_path(fake_colab_bin: Path, tmp_path: Path) -> None:
    """Bash setup scripts (such as EasyDeLSetup using set -euo pipefail) run under bash with target Python PATH."""

    state_dir = tmp_path / "bash-setup-state"
    bash_setup = textwrap.dedent(
        """\
        #!/usr/bin/env bash
        set -euo pipefail
        items=(alpha beta)
        if [[ "${items[1]}" == "beta" ]]; then
            echo "bash-setup-ok path_head=${PATH%%:*}"
        fi
        """
    )

    @execute(
        ColabConfig(
            type=COLAB_GPUS.T4,
            colab_bin=str(fake_colab_bin),
            state_dir=str(state_dir),
            setup=bash_setup,
            poll_interval_s=0.05,
        ),
        workspace=False,
    )
    def check_env() -> str:
        return os.environ["PATH"].split(os.pathsep)[0]

    job = check_env.submit()
    head = job.result(timeout=30.0)
    assert head == str(Path(sys.executable).parent)
    assert f"bash-setup-ok path_head={head}" in job.logs()
    assert _read_colab_state(state_dir)["sessions"] == {}


@pytest.mark.fast
def test_direct_colab_live_log_streaming_and_retries(fake_colab_bin: Path, tmp_path: Path) -> None:
    """Phase 1 direct Colab streams incremental logs and honors failure + preemption retry budgets."""

    state_dir = tmp_path / "retry-stream-state"
    streamed: list[str] = []
    backend = DirectColabJobBackend()

    # 1) Live log streaming captures every emitted line before ephemeral teardown.
    cfg_stream = ColabConfig(
        type=COLAB_GPUS.L4,
        colab_bin=str(fake_colab_bin),
        state_dir=str(state_dir),
        poll_interval_s=0.03,
        stream_logs=True,
        retry_backoff_s=0.01,
    )

    def _emit_three() -> str:
        for step in (1, 2, 3):
            print(f"stream-line-{step}", flush=True)
            time.sleep(0.05)
        return "streamed-ok"

    job_stream = submit_direct_colab_callable(
        config=cfg_stream,
        callable_name="emit_three",
        artifact=dump_callable(_emit_three),
        backend=backend,
        log_sink=streamed.append,
    )
    assert job_stream.result(timeout=30.0) == "streamed-ok"
    assert [line for line in streamed if line.startswith("stream-line-")] == [
        "stream-line-1",
        "stream-line-2",
        "stream-line-3",
    ]
    assert _read_colab_state(state_dir)["sessions"] == {}

    # 2) Failure retry: fails on attempt 1, succeeds on attempt 2 only when max_failure_retries >= 1.
    def _flaky() -> int:
        attempt = int(os.environ.get("EYVAN_ATTEMPT", "1"))
        print(f"attempt={attempt}", flush=True)
        if attempt < 2:
            raise RuntimeError("transient first attempt failure")
        return 99

    cfg_no_retry = ColabConfig(
        type=COLAB_GPUS.T4,
        colab_bin=str(fake_colab_bin),
        state_dir=str(state_dir),
        max_failure_retries=0,
        poll_interval_s=0.03,
        retry_backoff_s=0.01,
    )
    job_fail = submit_direct_colab_callable(
        config=cfg_no_retry,
        callable_name="flaky_no_retry",
        artifact=dump_callable(_flaky),
        backend=backend,
    )
    with pytest.raises(EyvanJobError, match="transient first attempt failure"):
        job_fail.result(timeout=30.0)

    cfg_retry = ColabConfig(
        type=COLAB_GPUS.T4,
        colab_bin=str(fake_colab_bin),
        state_dir=str(state_dir),
        max_failure_retries=1,
        poll_interval_s=0.03,
        retry_backoff_s=0.01,
    )
    job_ok = submit_direct_colab_callable(
        config=cfg_retry,
        callable_name="flaky_with_retry",
        artifact=dump_callable(_flaky),
        backend=backend,
    )
    assert job_ok.result(timeout=30.0) == 99
    assert "failure retry 1/1" in job_ok.logs()
    assert _read_colab_state(state_dir)["sessions"] == {}

    # 3) Preemption retry: externally stopping the first session mid-run spins up a fresh runtime and succeeds.
    preempt_flag = tmp_path / "did-preempt.flag"

    def _preemptable() -> str:
        if not preempt_flag.exists():
            # Wait briefly so the test kills this session before completion, then re-runs on a fresh session.
            time.sleep(1.5)
        return f"recovered-attempt-{os.environ.get('EYVAN_ATTEMPT')}"

    cfg_preempt = ColabConfig(
        type=COLAB_GPUS.H100,
        colab_bin=str(fake_colab_bin),
        state_dir=str(state_dir),
        max_preemption_retries=2,
        poll_interval_s=0.05,
        retry_backoff_s=0.01,
    )
    job_preempt = submit_direct_colab_callable(
        config=cfg_preempt,
        callable_name="preemptable",
        artifact=dump_callable(_preemptable),
        backend=backend,
    )
    entry = backend._get(job_preempt.id)
    first_session = entry.session
    # Signal the first child cleanly, mark flag so attempt 2 returns immediately, and vanish session 1.
    preempt_flag.write_text("1", encoding="utf-8")
    rt = ColabCliRuntime(colab_bin=str(fake_colab_bin), state_dir=state_dir)
    rt.stop_session(first_session)

    recovered = job_preempt.result(timeout=30.0)
    assert recovered == "recovered-attempt-2"
    assert "preemption retry 1/2" in job_preempt.logs()
    assert _read_colab_state(state_dir)["sessions"] == {}
    assert not _ACTIVE_EPHEMERAL_SESSIONS
    backend.close()


@pytest.mark.fast
def test_colab_execution_driver_log_page_and_standalone_staged_callable(fake_colab_bin: Path, tmp_path: Path) -> None:
    """Phase 2 ColabExecutionDriver supports cursor-based log_page() and standalone staged callable_worker."""

    # Unit check on entrypoint rewriting (including nested dependency_entry -> callable_worker).
    rewritten, used, needs_cp = rewrite_colab_staged_entrypoint(
        "python -I -m eyvan.worker.runtime.dependency_entry --require einops -- "
        "python -I -m eyvan.worker.runtime.callable_worker --sha256 abc --python 3.13"
    )
    assert used is True
    assert needs_cp is True
    assert f"{COLAB_STAGED_RUNNER_DIR}/dependency_entry.py" in rewritten
    assert f"{COLAB_STAGED_RUNNER_DIR}/eyvan_oci_callable_worker.py" in rewritten
    assert "eyvan.worker.runtime" not in rewritten

    colab_dir = tmp_path / "phase2-colab-state"
    exec_state_dir = tmp_path / "phase2-exec-records"
    fleet_state = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    cap_driver = ColabCapacityDriver(fleet_state, colab_bin=str(fake_colab_bin), state_dir=colab_dir)
    obs = cap_driver.apply_capacity(
        "cell-phase2-1",
        {
            "provider": "colab",
            "capacity_backend": "colab",
            "executor": "colab-cli",
            "accelerator_type": "A100",
            "capacity_class": "spot",
            "region": "colab",
        },
        _ctx("cap-p2", generation=1, token="tok-p2"),
    )
    resolver = ExecutionDriverResolver(backend="colab-cli", state_dir=exec_state_dir)
    exec_driver = resolver.resolve("cell-phase2-1", obs)
    assert isinstance(exec_driver, ColabExecutionDriver)
    assert isinstance(exec_driver, StructuredLogExecutionDriver)

    # 1) Cursor-based log_page() pagination.
    rid_logs = exec_driver.submit(
        {
            "entrypoint": "printf 'line-a\\nline-b\\nline-c\\nline-d\\n'",
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "wl-logpage"},
        },
        _ctx("sub-logpage", generation=1, token="tok-p2"),
    )
    deadline = time.monotonic() + 15.0
    while exec_driver.status(rid_logs).status is not ExecutionWorkloadStatus.SUCCEEDED:
        assert time.monotonic() < deadline
        time.sleep(0.05)

    p1 = exec_driver.log_page(rid_logs, after="", limit=2)
    assert not p1.unavailable
    assert [r.message for r in p1.records] == ["line-a", "line-b"]
    assert p1.next_cursor.startswith("b")

    p2 = exec_driver.log_page(rid_logs, after=p1.next_cursor, limit=2)
    assert not p2.unavailable
    assert [r.message for r in p2.records] == ["line-c", "line-d"]

    p3 = exec_driver.log_page(rid_logs, after=p2.next_cursor, limit=2)
    assert not p3.unavailable
    assert p3.records == ()
    assert p3.next_cursor == p2.next_cursor

    bad = exec_driver.log_page(rid_logs, after="not-a-cursor", limit=2)
    assert bad.unavailable

    # 2) Real standalone callable_worker execution (python3 -I without importing host eyvan!).
    art = dump_callable(lambda: {"ok": True, "value": 1234})
    callable_file = tmp_path / "callable.bin"
    result_file = tmp_path / "result.bin"
    callable_file.write_bytes(art.payload)

    callable_cmd = (
        f"python -I -m eyvan.worker.runtime.callable_worker "
        f"--sha256 {art.sha256} --python {art.python} --format-version {art.format_version} "
        f"--uri {callable_file} --result-uri {result_file}"
    )
    rid_call = exec_driver.submit(
        {
            "entrypoint": callable_cmd,
            "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
            "metadata": {"eyvan_workload_id": "wl-staged-callable"},
        },
        _ctx("sub-staged-callable", generation=1, token="tok-p2"),
    )
    deadline = time.monotonic() + 20.0
    st = exec_driver.status(rid_call)
    while st.status not in {ExecutionWorkloadStatus.SUCCEEDED, ExecutionWorkloadStatus.FAILED}:
        assert time.monotonic() < deadline, f"staged callable timed out: {st}"
        time.sleep(0.05)
        st = exec_driver.status(rid_call)
    assert st.status is ExecutionWorkloadStatus.SUCCEEDED, exec_driver.logs(rid_call)
    assert load_result(result_file.read_bytes()) == {"ok": True, "value": 1234}

    cap_driver.release("cell-phase2-1", _ctx("rel-p2", generation=1, token="tok-p2"))
    resolver.close()
    assert _read_colab_state(colab_dir)["sessions"] == {}
