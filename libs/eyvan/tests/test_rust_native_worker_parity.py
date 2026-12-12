# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Live loopback wire-parity tests for the Rust ``eyvan-native-worker`` daemon,
stdlib ``callable_shim.py`` runner, and static binary GCP bootstrap.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import http.server
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import typing as tp
from pathlib import Path

import httpx
import pytest

from eyvan._internal.workspace import build_workspace
from eyvan.capacity.drivers.base import (
    ExecutionWorkloadStatus,
    MutationContext,
    StaleMutationError,
    UnsupportedCapabilityError,
)
from eyvan.capacity.providers.gcp.runtime.binary_bootstrap import (
    LocalNativeWorkerBinaryProvider,
    NativeWorkerBinaryError,
    build_static_binary_worker_startup_script,
    normalize_native_worker_binary_uri,
)
from eyvan.capacity.providers.gcp.runtime.bootstrap import (
    GcpRuntimeBinaryBuildError,
    GcpRuntimeBootstrap,
)
from eyvan.capacity.providers.gcp.runtime.profile import GcpNativeRuntimeProfile
from eyvan.worker.agent.models import AgentBuild, NativeWorkerHealth
from eyvan.worker.runtime.callable_protocol import dump_callable, load_result
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.stage_executor import AssetStageVerdict

_REPO_EYVAN_DIR = Path(__file__).resolve().parents[1]
_CALLABLE_SHIM_PATH = _REPO_EYVAN_DIR / "eyvan" / "worker" / "runtime" / "callable_shim.py"
_CRATE_DIR = _REPO_EYVAN_DIR / "rust" / "crates" / "eyvan-native-worker"


def _locate_native_worker_binary() -> Path:
    candidates = (
        _CRATE_DIR / "target" / "release" / "eyvan-native-worker",
        _CRATE_DIR / "target" / "debug" / "eyvan-native-worker",
        _REPO_EYVAN_DIR / "rust" / "target" / "release" / "eyvan-native-worker",
        _REPO_EYVAN_DIR / "rust" / "target" / "debug" / "eyvan-native-worker",
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    pytest.fail(
        "compiled eyvan-native-worker binary not found; build with "
        "`cargo build --release --manifest-path libs/eyvan/rust/crates/eyvan-native-worker/Cargo.toml`"
    )


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_healthz(endpoint: str, proc: subprocess.Popen[bytes], *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    with httpx.Client(timeout=1.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                raise AssertionError(f"eyvan-native-worker exited early ({proc.returncode}): {stderr}")
            try:
                resp = client.get(f"{endpoint}/healthz")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError as exc:
                last_err = exc
            time.sleep(0.03)
    raise AssertionError(f"eyvan-native-worker did not become ready at {endpoint}: {last_err}")


def _wait_status(
    driver: NativeRemoteExecutor,
    remote_id: str,
    expected: set[ExecutionWorkloadStatus],
    *,
    timeout_s: float = 15.0,
) -> ExecutionWorkloadStatus:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        obs = driver.status(remote_id)
        last = obs
        if obs.status in expected:
            return obs.status
        time.sleep(0.05)
    raise AssertionError(f"workload {remote_id!r} never reached {expected}; last observation: {last}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} is still alive after teardown")


class _RunningWorker:
    def __init__(
        self,
        *,
        tmp_path: Path,
        secret: str = "synthetic-worker-bearer-token-01",
        use_secret_file: bool = False,
        stage_dir: Path | None = None,
        stage_sources: str | None = None,
        with_callable_shim: bool = True,
    ) -> None:
        self.binary = _locate_native_worker_binary()
        self.port = _free_loopback_port()
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self.secret = secret
        self.state_dir = tmp_path / f"state-{self.port}"
        self.secret_file = tmp_path / f"secret-{self.port}.txt" if use_secret_file else None
        self.proc: subprocess.Popen[bytes] | None = None
        self._stage_dir = stage_dir
        self._stage_sources = stage_sources
        self._with_callable_shim = with_callable_shim

    def __enter__(self) -> _RunningWorker:
        cmd = [
            str(self.binary),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--state-dir",
            str(self.state_dir),
            "--python-bin",
            sys.executable,
        ]
        if self._with_callable_shim:
            cmd.extend(["--callable-shim", str(_CALLABLE_SHIM_PATH)])
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(self.state_dir)),
            "LANG": "C.UTF-8",
        }
        if self.secret_file is not None:
            self.secret_file.write_text(f"{self.secret}\n", encoding="utf-8")
            self.secret_file.chmod(0o600)
            cmd.extend(["--secret-file", str(self.secret_file)])
        else:
            env["EYVAN_NATIVE_WORKER_SECRET"] = self.secret
        if self._stage_dir is not None:
            env["EYVAN_CELL_STAGE_DIR"] = str(self._stage_dir)
        if self._stage_sources is not None:
            env["EYVAN_CELL_STAGE_SOURCES"] = self._stage_sources
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _wait_healthz(self.endpoint, self.proc)
        return self

    def stop_daemon(self) -> int:
        assert self.proc is not None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                return self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                return self.proc.wait(timeout=5.0)
        return self.proc.returncode

    def __exit__(self, *args: object) -> None:
        if self.proc is not None:
            self.stop_daemon()
            if self.proc.stdout:
                self.proc.stdout.close()
            if self.proc.stderr:
                self.proc.stderr.close()


def _ctx(key: str, gen: int = 1, token: str = "tok-1") -> MutationContext:
    return MutationContext(idempotency_key=key, generation=gen, fencing_token=token)


def _spec(
    entrypoint: str,
    *,
    workload_id: str,
    submission_id: str | None = None,
    environment: dict[str, str] | None = None,
    replicas: int = 1,
) -> dict[str, tp.Any]:
    return {
        "entrypoint": entrypoint,
        "submission_id": submission_id or workload_id,
        "environment": environment or {},
        "gang": {"replicas": replicas, "per_replica": {"cpu": 1}},
        "metadata": {"eyvan_workload_id": workload_id},
    }


def test_health_build_auth_and_one_use_secret_file(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path, use_secret_file=True) as worker:
        # One-use --secret-file must be unlinked immediately on startup
        assert worker.secret_file is not None
        assert not worker.secret_file.exists()

        with httpx.Client(base_url=worker.endpoint, timeout=5.0) as raw:
            # Unauthenticated liveness
            r_healthz = raw.get("/healthz")
            assert r_healthz.status_code == 200
            assert NativeWorkerHealth.model_validate_json(r_healthz.content) == NativeWorkerHealth(
                status="ok", runtime="native-worker"
            )

            # Missing, wrong, and raw non-ASCII latin-1 bearer headers all answer 401 (never 500)
            assert raw.get("/api/v1/health").status_code == 401
            assert raw.get("/api/v1/health", headers={"Authorization": "Bearer wrong-token"}).status_code == 401
            with socket.create_connection(("127.0.0.1", worker.port), timeout=5.0) as sock:
                sock.sendall(
                    b"GET /api/v1/build HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Authorization: Bearer \xe9\xff\r\n"
                    b"Connection: close\r\n\r\n"
                )
                raw_resp = sock.recv(4096)
            assert raw_resp.startswith(b"HTTP/1.1 401 ")

        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            assert driver.health() is True
            build = driver.build()
            assert isinstance(build, AgentBuild)
            assert build.origin == "native-binary"
            expected_digest = f"sha256:{hashlib.sha256(worker.binary.read_bytes()).hexdigest()}"
            assert build.source_digest == expected_digest
            assert build.file_count == 1
        finally:
            driver.close()


def test_workload_lifecycle_logs_log_page_process_status_exec_and_secret_scrub(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path) as worker:
        # 422 when eyvan_workload_id is missing
        with httpx.Client(base_url=worker.endpoint, timeout=5.0) as raw:
            r_missing = raw.post(
                "/api/v1/workloads",
                headers={"Authorization": f"Bearer {worker.secret}"},
                json={
                    "mutation": {"idempotency_key": "k-missing", "generation": 1, "fencing_token": "tok-1"},
                    "spec": {
                        "entrypoint": "echo hi",
                        "submission_id": "missing-id",
                        "environment": {},
                        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
                        "metadata": {},
                    },
                },
            )
            assert r_missing.status_code == 422

        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            # 400 invalid_configuration -> ValueError via NativeRemoteExecutor
            with pytest.raises(ValueError, match="exactly one replica"):
                driver.submit(
                    _spec("echo bad-gang", workload_id="wl-bad-gang", replicas=2),
                    _ctx("k-bad-gang"),
                )

            # Submit a workload that verifies EYVAN_NATIVE_WORKER_SECRET was scrubbed,
            # prints 4 lines, and stays alive for introspection + exec.
            script = (
                "import os, sys, time; "
                "print('SCRUB=' + repr(os.environ.get('EYVAN_NATIVE_WORKER_SECRET'))); "
                "print('LINE_ONE'); "
                "print('LINE_TWO'); "
                "print('LINE_THREE', flush=True); "
                "time.sleep(30)"
            )
            remote_id = driver.submit(
                _spec(
                    f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}",
                    workload_id="wl-life",
                    environment={"APP_TAG": "parity-check"},
                ),
                _ctx("k-life"),
            )
            assert remote_id == "wl-life"
            _wait_status(driver, remote_id, {ExecutionWorkloadStatus.RUNNING})

            # Wait until all 4 lines are flushed to stdout log
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if "LINE_THREE" in driver.logs(remote_id):
                    break
                time.sleep(0.05)
            logs_text = driver.logs(remote_id)
            assert "SCRUB=None" in logs_text
            assert worker.secret not in logs_text

            # Resumable structured log_page pagination via NativeRemoteExecutor (uses log_page_from_json)
            page1 = driver.log_page(remote_id, after="", limit=2)
            assert not page1.unavailable
            assert len(page1.records) == 2
            assert page1.next_cursor.startswith("b")

            page2 = driver.log_page(remote_id, after=page1.next_cursor, limit=10)
            assert not page2.unavailable
            combined = [rec.message for rec in (*page1.records, *page2.records)]
            assert combined == ["SCRUB=None", "LINE_ONE", "LINE_TWO", "LINE_THREE"]

            # Follow-up poll from latest cursor produces zero duplicates
            page3 = driver.log_page(remote_id, after=page2.next_cursor, limit=10)
            assert not page3.unavailable
            assert page3.records == ()
            assert page3.next_cursor == page2.next_cursor

            # Live process introspection
            ps = driver.process_status(remote_id)
            assert ps["observed"] is True
            assert ps["status"] == "RUNNING"
            assert isinstance(ps["main_pid"], int) and ps["main_pid"] > 0
            assert isinstance(ps["pids"], list) and len(ps["pids"]) >= 1

            # Diagnostic exec beside workload (no shell injection, sees EYVAN_SOURCE_JOB_ID, redacts eyvs1 tokens)
            exec_res = driver.exec_in_workload(
                remote_id,
                [
                    sys.executable,
                    "-c",
                    (
                        "import os; print(os.environ['EYVAN_SOURCE_JOB_ID'], "
                        "os.environ['APP_TAG'], 'eyvs1.secretA.secretB')"
                    ),
                ],
                timeout_s=10.0,
            )
            assert exec_res["exit_code"] == 0
            assert "wl-life parity-check <redacted secret>" in str(exec_res["stdout"])
            assert "secretA" not in str(exec_res["stdout"])

            # Stop (async signal) and retire (waits for terminal group quiescence)
            driver.stop(remote_id, _ctx("k-life-stop"))
            _wait_status(driver, remote_id, {ExecutionWorkloadStatus.STOPPED})
            driver.retire(remote_id, _ctx("k-life-retire"))
            assert driver.status(remote_id).status is ExecutionWorkloadStatus.STOPPED
        finally:
            driver.close()


def test_stale_mutation_409_and_logical_workload_supersede(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path) as worker:
        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            pid_file = tmp_path / "run1-grandchild.pid"
            spawn_script = (
                "import subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
                "time.sleep(60)"
            )
            rid1 = driver.submit(
                _spec(
                    f"{shlex.quote(sys.executable)} -c {shlex.quote(spawn_script)}",
                    workload_id="wl-logical-fence",
                    submission_id="wl-logical-fence-run1",
                ),
                _ctx("k-run1", gen=5, token="tok-5"),
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not pid_file.exists():
                time.sleep(0.05)
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert _pid_alive(grandchild_pid)

            # Stale generation / wrong fencing token rejected with HTTP 409 -> StaleMutationError
            stale_gen = _ctx("k-stale-gen", gen=4, token="tok-4")
            wrong_tok = _ctx("k-wrong-tok", gen=5, token="tok-wrong")
            with pytest.raises(StaleMutationError):
                driver.stop(rid1, stale_gen)
            with pytest.raises(StaleMutationError):
                driver.retire(rid1, wrong_tok)
            with pytest.raises(StaleMutationError):
                driver.notify_reclaim(rid1, notice={"reason": "test"}, grace_s=30, context=stale_gen)
            with pytest.raises(StaleMutationError):
                driver.checkpoint(rid1, hook="echo ckpt", output_uri=None, context=wrong_tok)

            # Higher generation submission for the SAME eyvan_workload_id supersedes run1 + kills grandchild
            rid2 = driver.submit(
                _spec(
                    f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(0.1)'",
                    workload_id="wl-logical-fence",
                    submission_id="wl-logical-fence-run2",
                ),
                _ctx("k-run2", gen=6, token="tok-6"),
            )
            assert rid2 == "wl-logical-fence-run2"
            _wait_pid_dead(grandchild_pid)
            _wait_status(driver, rid2, {ExecutionWorkloadStatus.SUCCEEDED})
        finally:
            driver.close()


def test_reclaim_notice_sigusr1_checkpoint_receipt_and_checkpoint_hook(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path) as worker:
        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            ready_file = tmp_path / "reclaim-ready.flag"
            hook_out = tmp_path / "ckpt-hook.json"
            reclaim_script = f"""
import json, os, signal, sys, time
from pathlib import Path

got = False
def handler(_signum, _frame):
    global got
    got = True

signal.signal(signal.SIGUSR1, handler)
Path({str(ready_file)!r}).write_text("ready")
deadline = time.monotonic() + 15.0
while not got and time.monotonic() < deadline:
    time.sleep(0.05)
assert got, "did not receive SIGUSR1"
notice_path = Path(os.environ["EYVAN_RECLAIM_NOTICE_PATH"])
notice = json.loads(notice_path.read_text())
assert notice["reason"] == "spot-preemption-test"
assert notice["grace_seconds"] == 45
receipt_path = Path(os.environ["EYVAN_CHECKPOINT_RECEIPT_PATH"])
receipt_path.write_text(json.dumps({{"checkpoint_uri": "gs://test-bucket/ckpt-step-42", "step": 42}}))
"""
            rid = driver.submit(
                _spec(
                    f"{shlex.quote(sys.executable)} -c {shlex.quote(reclaim_script)}",
                    workload_id="wl-reclaim",
                ),
                _ctx("k-reclaim", gen=1, token="tok-1"),
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not ready_file.exists():
                time.sleep(0.05)
            assert ready_file.exists()

            # Before receipt is written, checkpoint_uri is None
            assert driver.read_checkpoint_uri(rid) is None

            # Trigger checkpoint hook route and verify hook env
            hook_py = (
                f"import json, os; open({str(hook_out)!r}, 'w').write("
                "json.dumps({'src': os.environ['EYVAN_SOURCE_JOB_ID'], 'uri': os.environ['EYVAN_CHECKPOINT_URI']}))"
            )
            ckpt_id = driver.checkpoint(
                rid,
                hook=f"{shlex.quote(sys.executable)} -c {shlex.quote(hook_py)}",
                output_uri="gs://test-bucket/manual-ckpt",
                context=_ctx("k-ckpt", gen=1, token="tok-1"),
            )
            assert ckpt_id == "k-ckpt"
            _wait_status(driver, ckpt_id, {ExecutionWorkloadStatus.SUCCEEDED})
            hook_payload = json.loads(hook_out.read_text(encoding="utf-8"))
            assert hook_payload == {"src": "wl-reclaim", "uri": "gs://test-bucket/manual-ckpt"}

            # Deliver reclaim notice -> SIGUSR1 -> receipt written -> STOPPED -> GET /checkpoint-uri returns URI
            driver.notify_reclaim(
                rid,
                notice={
                    "reason": "spot-preemption-test",
                    "requested_by": "test-suite",
                    "policy": "requeue",
                    "workload_id": "wl-reclaim",
                },
                grace_s=45,
                context=_ctx("k-reclaim-notice", gen=1, token="tok-1"),
            )
            _wait_status(driver, rid, {ExecutionWorkloadStatus.STOPPED})
            assert driver.read_checkpoint_uri(rid) == "gs://test-bucket/ckpt-step-42"
        finally:
            driver.close()


def test_zero_orphan_grandchild_processes_on_stop_and_daemon_shutdown(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path) as worker:
        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            pid_file_1 = tmp_path / "gc-1.pid"
            pid_file_2 = tmp_path / "gc-2.pid"
            for idx, pf in ((1, pid_file_1), (2, pid_file_2)):
                cmd = (
                    "import subprocess, sys, time; "
                    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"open({str(pf)!r}, 'w').write(str(p.pid)); "
                    "time.sleep(60)"
                )
                driver.submit(
                    _spec(f"{shlex.quote(sys.executable)} -c {shlex.quote(cmd)}", workload_id=f"wl-gc-{idx}"),
                    _ctx(f"k-gc-{idx}"),
                )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not (pid_file_1.exists() and pid_file_2.exists()):
                time.sleep(0.05)
            gc1 = int(pid_file_1.read_text(encoding="utf-8").strip())
            gc2 = int(pid_file_2.read_text(encoding="utf-8").strip())
            assert _pid_alive(gc1)
            assert _pid_alive(gc2)

            # Stop wl-gc-1 -> gc1 is killed & reaped while gc2 stays alive
            driver.stop("wl-gc-1", _ctx("k-gc-1-stop"))
            _wait_pid_dead(gc1)
            assert _pid_alive(gc2)
        finally:
            driver.close()

        # Graceful SIGTERM of the Rust daemon itself must reap remaining wl-gc-2 + gc2
        rc = worker.stop_daemon()
        assert rc == 0
        _wait_pid_dead(gc2)


def test_stage_actions_empty_allowlist_returns_501(tmp_path: Path) -> None:
    with _RunningWorker(tmp_path=tmp_path, stage_sources=None) as worker:
        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            with pytest.raises(UnsupportedCapabilityError, match="EYVAN_CELL_STAGE_SOURCES"):
                driver.stage("cell-a", "/tmp/anything.bin", max_bytes=1024)
            with pytest.raises(UnsupportedCapabilityError):
                driver.measure("cell-a", "/tmp/anything.bin", max_bytes=1024)
            with pytest.raises(UnsupportedCapabilityError):
                driver.evict("cell-a", "/tmp/anything.bin")
        finally:
            driver.close()


def test_stage_actions_allowlist_sha256_verify_quarantine_symlink_and_http_resume(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    assets_dir = root / "allowed-assets"
    outside_dir = root / "outside-assets"
    stage_dir = root / "stages"
    assets_dir.mkdir()
    outside_dir.mkdir()

    local_payload = b"eyvan-staged-weights-payload-v1" * 16
    local_sha = hashlib.sha256(local_payload).hexdigest()
    local_file = assets_dir / "model.bin"
    local_file.write_bytes(local_payload)

    outside_file = outside_dir / "secret.bin"
    outside_file.write_bytes(b"forbidden")

    symlink_file = assets_dir / "escape-link.bin"
    symlink_file.symlink_to(outside_file)

    # Local loopback HTTP server that interrupts the first GET halfway so we exercise
    # fsynced `.part` checkpoint + HTTP `Range: bytes=<offset>-` 206 resume.
    http_payload = b"HTTP-RESUME-BLOCK-" * 512  # 9216 bytes
    http_sha = hashlib.sha256(http_payload).hexdigest()
    get_state = {"calls": 0, "saw_range": False}

    class _ResumableHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def do_HEAD(self) -> None:
            if self.path != "/assets/shard.bin":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(http_payload)))
            self.end_headers()

        def do_GET(self) -> None:
            if self.path != "/assets/shard.bin":
                self.send_response(404)
                self.end_headers()
                return
            get_state["calls"] += 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                get_state["saw_range"] = True
                start = int(rng.removeprefix("bytes=").split("-", 1)[0])
                chunk = http_payload[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{len(http_payload) - 1}/{len(http_payload)}")
                self.end_headers()
                self.wfile.write(chunk)
                return
            # First un-ranged GET: send 200 with full Content-Length, write half, then close socket abruptly
            self.send_response(200)
            self.send_header("Content-Length", str(len(http_payload)))
            self.end_headers()
            self.wfile.write(http_payload[:4096])
            self.wfile.flush()

    http_port = _free_loopback_port()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", http_port), _ResumableHandler)
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()

    try:
        http_prefix = f"http://127.0.0.1:{http_port}/assets"
        sources = f"{assets_dir},{http_prefix}"
        with _RunningWorker(tmp_path=root, stage_dir=stage_dir, stage_sources=sources) as worker:
            driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
            try:
                # 1) Local measure -> stage -> evict
                measured = driver.measure("cell-1", str(local_file), max_bytes=len(local_payload) + 64)
                assert measured.verdict is AssetStageVerdict.OK
                assert measured.size_bytes == len(local_payload)
                assert measured.digest is None

                staged = driver.stage("cell-1", f"{local_file}#sha256={local_sha}", max_bytes=len(local_payload) + 64)
                assert staged.verdict is AssetStageVerdict.OK
                assert staged.size_bytes == len(local_payload)
                assert staged.digest == f"sha256:{local_sha}"
                assert staged.path is not None and Path(staged.path).read_bytes() == local_payload

                evicted = driver.evict("cell-1", f"{local_file}#sha256={local_sha}")
                assert evicted.verdict is AssetStageVerdict.OK
                assert evicted.size_bytes == 0
                assert evicted.digest is None
                assert not Path(staged.path).exists()

                # 2) Outside allowlist, traversal, symlink, and byte bound all REFUSED
                assert driver.stage("cell-1", str(outside_file), max_bytes=1024).verdict is AssetStageVerdict.REFUSED
                assert (
                    driver.stage("cell-1", f"{assets_dir}/../outside-assets/secret.bin", max_bytes=1024).verdict
                    is AssetStageVerdict.REFUSED
                )
                assert driver.stage("cell-1", str(symlink_file), max_bytes=1024).verdict is AssetStageVerdict.REFUSED
                assert driver.stage("cell-1", str(local_file), max_bytes=4).verdict is AssetStageVerdict.REFUSED

                # 3) Digest mismatch -> REFUSED and bytes quarantined on disk (unpublished)
                wrong_sha = "0" * 64
                bad = driver.stage("cell-1", f"{local_file}#sha256={wrong_sha}", max_bytes=len(local_payload) + 64)
                assert bad.verdict is AssetStageVerdict.REFUSED
                assert bad.size_bytes == 0
                assert bad.digest is None
                quarantined_files = list((stage_dir / "cell-1" / "quarantine").iterdir())
                assert len(quarantined_files) == 1
                assert quarantined_files[0].read_bytes() == local_payload

                # 4) HTTP fetch interrupted mid-stream -> INCONCLUSIVE + `.part` saved -> resumed via Range 206 -> OK
                http_asset = f"{http_prefix}/shard.bin#sha256={http_sha}"
                first = driver.stage("cell-2", http_asset, max_bytes=len(http_payload) + 64)
                assert first.verdict is AssetStageVerdict.INCONCLUSIVE
                part_files = list((stage_dir / "cell-2" / "partial").glob("*.part"))
                assert len(part_files) == 1 and part_files[0].stat().st_size == 4096

                second = driver.stage("cell-2", http_asset, max_bytes=len(http_payload) + 64)
                assert second.verdict is AssetStageVerdict.OK
                assert second.size_bytes == len(http_payload)
                assert second.digest == f"sha256:{http_sha}"
                assert get_state["saw_range"] is True
                assert second.path is not None and Path(second.path).read_bytes() == http_payload
            finally:
                driver.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_callable_shim_roundtrip_via_rust_daemon_and_zero_eyvan_imports(tmp_path: Path) -> None:
    # Verify callable_shim.py imports ZERO eyvan modules
    tree = ast.parse(_CALLABLE_SHIM_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("eyvan"), f"callable_shim must not import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("eyvan"), f"callable_shim must not import from {mod}"

    # Build a real workspace bundle containing a custom helper module
    ws_src = tmp_path / "user_project"
    ws_src.mkdir()
    (ws_src / "custom_math.py").write_text(
        "def scale(x, factor=10):\n    return x * factor + 7\n",
        encoding="utf-8",
    )
    archive = build_workspace(ws_src, respect_gitignore=False)
    ws_file = tmp_path / "workspace.tar.gz"
    ws_file.write_bytes(archive.payload)

    signing_key = b"synthetic-hmac-signing-key-for-test"
    ws_sig = hmac.new(signing_key, archive.payload, hashlib.sha256).hexdigest()

    def _run_job(val: int, *, factor: int) -> dict[str, int]:
        import custom_math  # type: ignore[import-not-found]

        return {"answer": custom_math.scale(val, factor=factor)}

    artifact = dump_callable(_run_job, signing_key=signing_key)
    artifact_file = tmp_path / "callable.pkl"
    artifact_file.write_bytes(artifact.payload)
    result_file = tmp_path / "result.bin"

    # Canonical Python worker entrypoint: Rust daemon rewrites `-m eyvan.worker.runtime.callable_worker`
    # into `--callable-shim <path>` so zero Eyvan install is needed in the workload env!
    entrypoint = " ".join(
        [
            "python",
            "-m",
            "eyvan.worker.runtime.callable_worker",
            "--uri",
            shlex.quote(f"file://{artifact_file}"),
            "--sha256",
            artifact.sha256,
            "--python",
            artifact.python,
            "--signature",
            artifact.signature or "",
            "--result-uri",
            shlex.quote(f"file://{result_file}"),
            "--workspace-uri",
            shlex.quote(f"file://{ws_file}"),
            "--workspace-sha256",
            archive.sha256,
            "--workspace-signature",
            ws_sig,
        ]
    )

    with _RunningWorker(tmp_path=tmp_path, with_callable_shim=True) as worker:
        driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
        try:
            rid = driver.submit(
                _spec(
                    entrypoint,
                    workload_id="wl-callable-shim",
                    environment={
                        "EYVAN_CALLABLE_SIGNING_KEY": signing_key.decode("utf-8"),
                        "EYVAN_CALL_ARGS_JSON": json.dumps([4]),
                        "EYVAN_CALL_KWARGS_JSON": json.dumps({"factor": 9}),
                        "EYVAN_WORKSPACE_DIR": str(tmp_path / "unpacked-ws"),
                    },
                ),
                _ctx("k-callable"),
            )
            final = _wait_status(driver, rid, {ExecutionWorkloadStatus.SUCCEEDED, ExecutionWorkloadStatus.FAILED})
            assert final is ExecutionWorkloadStatus.SUCCEEDED, f"callable failed: {driver.logs(rid)}"
            assert result_file.is_file()
            loaded = load_result(result_file.read_bytes(), signing_key=signing_key)
            assert loaded == {"answer": 43}

            # Tampered signature fails closed before unpickling
            bad_ep = entrypoint.replace(artifact.signature or "", "f" * 64, 1)
            rid_bad = driver.submit(
                _spec(
                    bad_ep,
                    workload_id="wl-callable-tampered",
                    environment={"EYVAN_CALLABLE_SIGNING_KEY": signing_key.decode("utf-8")},
                ),
                _ctx("k-callable-bad"),
            )
            bad_status = _wait_status(
                driver, rid_bad, {ExecutionWorkloadStatus.SUCCEEDED, ExecutionWorkloadStatus.FAILED}
            )
            assert bad_status is ExecutionWorkloadStatus.FAILED
            assert "signature mismatch" in driver.logs(rid_bad)
        finally:
            driver.close()


def test_binary_bootstrap_profile_staging_and_startup_script(tmp_path: Path) -> None:
    binary_file = tmp_path / "eyvan-native-worker-linux-amd64"
    binary_bytes = b"\x7fELF-synthetic-static-binary-payload"
    binary_file.write_bytes(binary_bytes)
    binary_sha = hashlib.sha256(binary_bytes).hexdigest()

    # 1) Profile backwards compatibility + content-addressed binary URI validation
    root = "gs://example-eyvan-artifacts/prod"
    wheel_uri = f"{root}/runtime/wheels/{'a' * 64}/eyvan-0.0.4-py3-none-any.whl"
    bin_uri = f"{root}/runtime/binaries/{binary_sha}/eyvan-native-worker-linux-amd64"

    legacy_profile = GcpNativeRuntimeProfile(
        project_id="example-project",
        artifact_root_uri=root,
        agent_shared_secret="s" * 48,
        native_worker_root_secret="r" * 48,
        native_worker_wheel_uri=wheel_uri,
    )
    assert "native_worker_binary_uri" not in legacy_profile.as_document()

    static_profile = GcpNativeRuntimeProfile(
        project_id="example-project",
        artifact_root_uri=root,
        agent_shared_secret="s" * 48,
        native_worker_root_secret="r" * 48,
        native_worker_wheel_uri=wheel_uri,
        native_worker_binary_uri=bin_uri,
    )
    doc = static_profile.as_document()
    assert doc["native_worker_binary_uri"] == bin_uri
    assert GcpNativeRuntimeProfile.from_document(doc) == static_profile

    with pytest.raises(NativeWorkerBinaryError):
        normalize_native_worker_binary_uri(
            "gs://other-bucket/prod/runtime/binaries/" + binary_sha + "/eyvan-native-worker",
            artifact_root_uri=root,
        )
    with pytest.raises(NativeWorkerBinaryError):
        normalize_native_worker_binary_uri(
            f"{root}/runtime/binaries/not-a-sha/eyvan-native-worker",
            artifact_root_uri=root,
        )

    # 2) GcpRuntimeBootstrap.stage_native_worker_binary verifies SHA-256 + --no-clobber + race confirmation
    recorded_cmds: list[tuple[str, ...]] = []

    class _UnusedWheelBuilder:
        def build(self) -> Path:
            raise AssertionError("wheel builder must not be invoked when staging a static binary")

    def fake_gcloud(
        args: tp.Sequence[str],
        *,
        check: bool,
        capture_output: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]:
        del check, capture_output, timeout
        cmd = tuple(args)
        recorded_cmds.append(cmd)
        if cmd[:4] == ("gcloud", "storage", "objects", "describe"):
            # First describe says 404; second describe (after collision) says 0
            count = sum(1 for c in recorded_cmds if c[:4] == ("gcloud", "storage", "objects", "describe"))
            if count == 1:
                return subprocess.CompletedProcess(cmd, 1, b"", b"HTTPError 404: Not Found")
            return subprocess.CompletedProcess(cmd, 0, b"ok\n", b"")
        if cmd[:3] == ("gcloud", "storage", "cp"):
            assert "--no-clobber" in cmd
            return subprocess.CompletedProcess(cmd, 1, b"", b"PreconditionFailed: object already exists")
        raise AssertionError(f"unexpected gcloud call: {cmd}")

    bootstrap = GcpRuntimeBootstrap(
        wheel_builder=_UnusedWheelBuilder(),
        runner=fake_gcloud,
        binary_provider=LocalNativeWorkerBinaryProvider(path=binary_file, expected_sha256=binary_sha),
    )
    updated_profile = bootstrap.stage_native_worker_binary(legacy_profile)
    assert updated_profile.native_worker_binary_uri == bin_uri

    # Wrong expected SHA-256 fails closed before any upload
    bad_bootstrap = GcpRuntimeBootstrap(
        wheel_builder=_UnusedWheelBuilder(),
        runner=fake_gcloud,
        binary_provider=LocalNativeWorkerBinaryProvider(path=binary_file, expected_sha256="0" * 64),
    )
    with pytest.raises(GcpRuntimeBinaryBuildError, match="SHA-256 mismatch"):
        bad_bootstrap.stage_native_worker_binary(legacy_profile)

    # 3) Static binary startup script verifies SHA-256, embeds callable_shim.py, and has zero pip/venv setup
    script = build_static_binary_worker_startup_script(
        binary_uri=bin_uri,
        binary_sha256=binary_sha,
        port=8100,
        state_dir="/var/lib/eyvan/native-worker",
        worker_secret_resource="projects/example-project/secrets/worker-key/versions/latest",
        runtime_env={"TPU_PROCESS_BOUNDS": "1,1,1"},
    )
    assert "sha256sum --check --strict" in script
    assert binary_sha in script
    assert "--callable-shim /opt/eyvan-native/callable_shim.py" in script
    assert "--systemd-transient" in script
    assert "--runtime-env-file /etc/eyvan-native/workload-runtime.json" in script
    assert "pip install" not in script
    assert "python3 -m venv" not in script


def test_stage_actions_blocks_ssrf_redirects_and_percent_encoded_traversal(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    stage_dir = root / "stages"
    target_payload = b"allowed-redirect-target-payload"
    secret_hits = {"count": 0}
    port = _free_loopback_port()

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _handle(self, *, send_body: bool) -> None:
            if self.path == "/assets/redir-outside":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/secret/meta")
                self.end_headers()
                return
            if self.path == "/assets/redir-metadata":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
                return
            if self.path == "/assets/redir-allowed":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/assets/target.bin")
                self.end_headers()
                return
            if self.path == "/assets/target.bin":
                self.send_response(200)
                self.send_header("Content-Length", str(len(target_payload)))
                self.end_headers()
                if send_body:
                    self.wfile.write(target_payload)
                return
            if self.path.startswith("/secret"):
                secret_hits["count"] += 1
                self.send_response(200)
                self.send_header("Content-Length", "6")
                self.end_headers()
                if send_body:
                    self.wfile.write(b"SECRET")
                return
            self.send_response(404)
            self.end_headers()

        def do_HEAD(self) -> None:
            self._handle(send_body=False)

        def do_GET(self) -> None:
            self._handle(send_body=True)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), _RedirectHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        prefix = f"http://127.0.0.1:{port}/assets"
        with _RunningWorker(tmp_path=root, stage_dir=stage_dir, stage_sources=prefix) as worker:
            driver = NativeRemoteExecutor(worker.endpoint, secret=worker.secret)
            try:
                # 1) Redirect outside allowlist (to another local path) -> REFUSED, target untouched
                out_res = driver.stage("cell-ssrf", f"{prefix}/redir-outside", max_bytes=1024)
                assert out_res.verdict is AssetStageVerdict.REFUSED
                assert secret_hits["count"] == 0

                # 2) Redirect to link-local cloud metadata service -> REFUSED
                meta_res = driver.measure("cell-ssrf", f"{prefix}/redir-metadata", max_bytes=1024)
                assert meta_res.verdict is AssetStageVerdict.REFUSED

                # 3) Percent-encoded traversal (%2e%2e and double-encoded %252e%252e) -> REFUSED
                for bad in (
                    f"{prefix}/%2e%2e/secret/meta",
                    f"{prefix}/%252e%252e/secret/meta",
                    f"{prefix}/..%2fsecret/meta",
                ):
                    res = driver.stage("cell-ssrf", bad, max_bytes=1024)
                    assert res.verdict is AssetStageVerdict.REFUSED
                assert secret_hits["count"] == 0

                # 4) Redirect staying strictly inside EYVAN_CELL_STAGE_SOURCES -> OK
                ok_res = driver.stage("cell-ssrf", f"{prefix}/redir-allowed", max_bytes=1024)
                assert ok_res.verdict is AssetStageVerdict.OK
                assert ok_res.size_bytes == len(target_payload)
                assert ok_res.path is not None and Path(ok_res.path).read_bytes() == target_payload
            finally:
                driver.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_callable_shim_archive_hardening_and_gcs_uri_validation(tmp_path: Path) -> None:
    import gzip
    import io
    import tarfile

    from eyvan.worker.runtime import callable_shim

    # 1) _parse_gcs rejects userinfo, port, query, fragment, and empty object
    assert callable_shim._parse_gcs("gs://example-bucket/path/to/obj.pkl") == (
        "example-bucket",
        "path/to/obj.pkl",
    )
    for bad_uri in (
        "gs://user:pass@example-bucket/obj.pkl",
        "gs://user@example-bucket/obj.pkl",
        "gs://example-bucket:443/obj.pkl",
        "gs://example-bucket/obj.pkl?alt=media",
        "gs://example-bucket/obj.pkl#frag",
        "gs://example-bucket/",
    ):
        with pytest.raises(ValueError, match="gs://bucket/object"):
            callable_shim._parse_gcs(bad_uri)

    # 2) Gzip-bomb decompressed stream cap fails closed before exhausting memory
    bomb_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=bomb_buf, mode="wb") as gz:
        gz.write(b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="decompressed stream expands beyond"):
        callable_shim._extract_workspace(
            bomb_buf.getvalue(),
            tmp_path / "bomb-dest",
            max_total_bytes=16 * 1024,
            max_files=10,
            max_stream_bytes=64 * 1024,
        )

    # 3) Trailing gzip bomb appended after a valid tar EOF marker is still caught
    trailing_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=trailing_buf, mode="wb") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            info = tarfile.TarInfo("ok.py")
            info.size = 4
            tf.addfile(info, io.BytesIO(b"x=1\n"))
        gz.write(b"\x00" * (512 * 1024))
    with pytest.raises(ValueError, match="decompressed stream expands beyond"):
        callable_shim._extract_workspace(
            trailing_buf.getvalue(),
            tmp_path / "trailing-bomb-dest",
            max_total_bytes=16 * 1024,
            max_files=10,
            max_stream_bytes=64 * 1024,
        )

    # 4) Traversal member (`../escape.py`) and symlink member are rejected
    for label, make_member in (
        (
            "traversal",
            lambda: (tarfile.TarInfo("../escape.py"), io.BytesIO(b"bad")),
        ),
        (
            "symlink",
            lambda: (
                (lambda i: (setattr(i, "type", tarfile.SYMTYPE), setattr(i, "linkname", "/etc/passwd"), i)[-1])(
                    tarfile.TarInfo("link.py")
                ),
                None,
            ),
        ),
    ):
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                info, data = make_member()
                if data is not None:
                    info.size = len(data.getvalue())
                    tf.addfile(info, data)
                else:
                    tf.addfile(info)
        with pytest.raises(ValueError):
            callable_shim._extract_workspace(buf.getvalue(), tmp_path / f"bad-{label}")

    # 5) Implicit nested ancestor directories count toward max_files
    deep_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=deep_buf, mode="wb") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            info = tarfile.TarInfo("a/b/c/d/e/f/leaf.py")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="creates more than 5 entries"):
        callable_shim._extract_workspace(
            deep_buf.getvalue(),
            tmp_path / "deep-dest",
            max_files=5,
        )
