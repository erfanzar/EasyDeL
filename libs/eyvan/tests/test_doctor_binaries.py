# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for ``eyvan doctor`` Rust data-plane binary health and fallback checks."""

from __future__ import annotations

import ast
import inspect
import sys
import types
import typing as tp
from pathlib import Path

import httpx
import pytest

from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.commands import doctor_binaries
from eyvan.sdk.commands.doctor import SERVER_STARTUP_CHECK, CheckStatus, DoctorCommandService
from eyvan.sdk.commands.doctor_binaries import (
    BINARY_CHECK_NAMES,
    DATA_PLANE_BINARIES,
    EYVANCORE_CHECK_NAME,
    BinaryMode,
    check_data_plane_binaries,
    discover_binary_candidate,
    inspect_data_plane_binary,
    inspect_eyvancore_accelerator,
    is_native_executable_file,
    probe_binary_version,
    probe_build_endpoint,
)
from eyvan.sdk.commands.state import CliSession, ContextOverrides
from eyvan.sdk.contexts import EyvanContextConfig

_GATEWAY_SPEC, _TRACKER_SPEC, _WORKER_SPEC = DATA_PLANE_BINARIES


class _NoopStore:
    def load(self) -> EyvanContextConfig:
        return EyvanContextConfig()

    def save(self, config: EyvanContextConfig) -> None:
        raise AssertionError("doctor must not mutate contexts")


class _FakeClient:
    def __init__(self, handler: tp.Callable[[str], tp.Any]) -> None:
        self._handler = handler

    def request(self, method: str, path: str, **_kwargs: tp.Any) -> tp.Any:
        del method
        return self._handler(path)


def _write_fake_native(path: Path, *, mode: int = 0o755, magic: bytes = b"\x7fELF\x02\x01\x01\x00") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(magic + b"\x00" * 32)
    path.chmod(mode)
    return path


def _write_python_script(path: Path, body: str, *, mode: int = 0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(mode)
    return path


class _TrackingTransport(httpx.BaseTransport):
    """Wraps MockTransport and tracks close() calls to prove zero leaked HTTP clients."""

    def __init__(self, handler: tp.Callable[[httpx.Request], httpx.Response]) -> None:
        self._inner = httpx.MockTransport(handler)
        self.closed = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(request)

    def close(self) -> None:
        self.closed = True
        self._inner.close()


def test_doctor_binaries_introduces_no_os_environ_knobs() -> None:
    """Binary health inspection must not read custom environment variables."""

    source = inspect.getsource(doctor_binaries)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
            assert node.attr not in {"environ", "getenv"}, f"unexpected os.{node.attr} usage in doctor_binaries.py"


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"\x7fELF\x02\x01", True),
        (b"\xcf\xfa\xed\xfe\x00", True),
        (b"\xfe\xed\xfa\xcf\x00", True),
        (b"\xca\xfe\xba\xbe\x00", True),
        (b"MZ\x90\x00", True),
        (b"#!/usr/bin/env python3\n", False),
        (b"plain text", False),
        (b"", False),
    ],
)
def test_native_executable_magic_classification(tmp_path: Path, header: bytes, expected: bool) -> None:
    candidate = tmp_path / "candidate"
    candidate.write_bytes(header)
    assert is_native_executable_file(candidate) is expected
    assert is_native_executable_file(tmp_path / "missing") is False


def test_absent_binary_reports_clean_python_fallback(tmp_path: Path) -> None:
    report = inspect_data_plane_binary(
        _GATEWAY_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
    )

    assert report.status == "pass"
    assert report.mode is BinaryMode.PYTHON_FALLBACK
    assert report.path is None
    assert "fallback" in report.detail
    assert "InferenceRouterRuntime" in report.detail
    assert report.remedy == ""


def test_absent_binary_still_probes_live_build_endpoint_and_closes_transport(tmp_path: Path) -> None:
    """Fallback components without a local console script (e.g. eyvan-gateway) still probe /api/v1/build."""

    transports: list[_TrackingTransport] = []

    def _ok_probe(url: str, *, path: str = "/api/v1/build", bearer_token: str | None = None):
        transport = _TrackingTransport(
            lambda req: httpx.Response(
                200,
                json={"version": "0.0.4", "origin": "rust-binary", "source_digest": "sha256:abcdef0123456789"},
                request=req,
            )
        )
        transports.append(transport)
        return probe_build_endpoint(url, path=path, bearer_token=bearer_token, transport=transport)

    ok_report = inspect_data_plane_binary(
        _GATEWAY_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        build_endpoint_url="http://127.0.0.1:8081",
        build_probe=_ok_probe,
    )
    assert ok_report.status == "pass"
    assert ok_report.mode is BinaryMode.PYTHON_FALLBACK
    assert ok_report.path is None
    assert ok_report.build_identity is not None
    assert ok_report.build_identity["version"] == "0.0.4"
    assert "live /api/v1/build (version=0.0.4, origin=rust-binary" in ok_report.detail

    def _err_probe(url: str, *, path: str = "/api/v1/build", bearer_token: str | None = None):
        transport = _TrackingTransport(lambda req: httpx.Response(503, json={"detail": "unavailable"}, request=req))
        transports.append(transport)
        return probe_build_endpoint(url, path=path, bearer_token=bearer_token, transport=transport)

    err_report = inspect_data_plane_binary(
        _GATEWAY_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        build_endpoint_url="http://127.0.0.1:8081",
        build_probe=_err_probe,
    )
    assert err_report.status == "warn"
    assert err_report.mode is BinaryMode.DEGRADED
    assert "HTTP 503" in err_report.detail
    assert "http://127.0.0.1:8081" in err_report.remedy
    assert len(transports) == 2 and all(t.closed for t in transports)


def test_non_executable_native_binary_warns_with_chmod_remedy(tmp_path: Path) -> None:
    binary = _write_fake_native(tmp_path / "eyvan-gateway", mode=0o644)

    report = inspect_data_plane_binary(
        _GATEWAY_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
    )

    assert report.status == "warn"
    assert report.mode is BinaryMode.DEGRADED
    assert report.path == binary
    assert report.executable is False
    assert report.is_native_binary is True
    assert "lacks execute permission" in report.detail
    assert f"chmod +x {binary}" in report.remedy


def test_python_console_script_is_classified_as_fallback_not_rust_binary(tmp_path: Path) -> None:
    script = _write_python_script(tmp_path / "eyvan-tracker", "print('python tracker')")

    report = inspect_data_plane_binary(
        _TRACKER_SPEC,
        search_dirs=(),
        which=lambda name: str(script) if name == "eyvan-tracker" else None,
    )

    assert report.status == "pass"
    assert report.mode is BinaryMode.PYTHON_FALLBACK
    assert report.path == script
    assert report.executable is True
    assert report.is_native_binary is False
    assert "Python script" in report.detail


def test_native_binary_takes_precedence_over_python_fallback_script(tmp_path: Path) -> None:
    rust_dir = tmp_path / "rust-bin"
    venv_dir = tmp_path / "venv-bin"
    native = _write_fake_native(rust_dir / "eyvan-tracker", mode=0o755)
    script = _write_python_script(venv_dir / "eyvan-tracker", "print('python tracker')")

    path, executable, is_native = discover_binary_candidate(
        "eyvan-tracker",
        search_dirs=(rust_dir,),
        which=lambda name: str(script) if name == "eyvan-tracker" else None,
    )

    assert path == native
    assert executable is True
    assert is_native is True


def test_probe_binary_version_handles_success_failure_empty_and_timeout(tmp_path: Path) -> None:
    good = _write_python_script(tmp_path / "good", "print('eyvan-gateway 0.0.4 (abcdef1)\\nextra line')")
    ok, line = probe_binary_version(good)
    assert ok is True
    assert line == "eyvan-gateway 0.0.4 (abcdef1)"

    failing = _write_python_script(tmp_path / "failing", "import sys; print('bad flag', file=sys.stderr); sys.exit(2)")
    ok, line = probe_binary_version(failing)
    assert ok is False
    assert "exit 2" in line
    assert "bad flag" in line

    empty = _write_python_script(tmp_path / "empty", "pass")
    ok, line = probe_binary_version(empty)
    assert ok is False
    assert "empty output" in line

    slow = _write_python_script(tmp_path / "slow", "import time; time.sleep(5)")
    ok, line = probe_binary_version(slow, timeout_s=0.1)
    assert ok is False
    assert "timed out" in line


def test_broken_native_binary_fails_with_rebuild_remedy(tmp_path: Path) -> None:
    binary = _write_fake_native(tmp_path / "eyvan-native-worker", mode=0o755)

    report = inspect_data_plane_binary(
        _WORKER_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        version_probe=lambda _path: (False, "could not execute: Exec format error"),
    )

    assert report.status == "fail"
    assert report.mode is BinaryMode.DEGRADED
    assert "Exec format error" in report.detail
    assert str(binary) in report.remedy


def test_live_build_endpoint_agreement_and_skew_detection(tmp_path: Path) -> None:
    binary = _write_fake_native(tmp_path / "eyvan-native-worker", mode=0o755)
    seen_auth: list[str | None] = []
    server_payload: dict[str, object] = {
        "version": "0.0.4",
        "origin": "rust-binary",
        "source_digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    }
    transports: list[_TrackingTransport] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/build"
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200, json=server_payload, request=request)

    def _probe(url: str, *, path: str = "/api/v1/build", bearer_token: str | None = None):
        transport = _TrackingTransport(_handle)
        transports.append(transport)
        return probe_build_endpoint(url, path=path, bearer_token=bearer_token, transport=transport)

    matched = inspect_data_plane_binary(
        _WORKER_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        version_probe=lambda _path: (True, "eyvan-native-worker 0.0.4"),
        build_endpoint_url="http://127.0.0.1:8100",
        bearer_token="synthetic-test-token-do-not-leak",
        build_probe=_probe,
    )
    assert matched.status == "pass"
    assert matched.mode is BinaryMode.RUST_NATIVE
    assert matched.path == binary
    assert "version=0.0.4" in matched.detail
    assert "origin=rust-binary" in matched.detail
    assert "synthetic-test-token-do-not-leak" not in matched.detail
    assert seen_auth == ["Bearer synthetic-test-token-do-not-leak"]

    server_payload["version"] = "0.0.3"
    skewed = inspect_data_plane_binary(
        _WORKER_SPEC,
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        version_probe=lambda _path: (True, "eyvan-native-worker 0.0.4"),
        build_endpoint_url="http://127.0.0.1:8100",
        build_probe=_probe,
    )
    assert skewed.status == "warn"
    assert skewed.mode is BinaryMode.DEGRADED
    assert "build skew" in skewed.detail
    assert "0.0.4" in skewed.detail and "0.0.3" in skewed.detail
    assert "restart or redeploy" in skewed.remedy
    assert all(t.closed for t in transports), "HTTP client transports must always close cleanly"


def test_live_build_endpoint_auth_required_and_unsupported_never_leak_tokens() -> None:
    statuses = iter([401, 404, 500])
    transports: list[_TrackingTransport] = []

    def _make_transport() -> _TrackingTransport:
        code = next(statuses)
        transport = _TrackingTransport(lambda req: httpx.Response(code, json={"detail": f"status-{code}"}, request=req))
        transports.append(transport)
        return transport

    token = "synthetic-secret-value-xyz"
    outcome_401, payload_401, note_401 = probe_build_endpoint(
        "http://127.0.0.1:8100",
        bearer_token=token,
        transport=_make_transport(),
    )
    assert outcome_401 == "auth_required"
    assert payload_401 is None
    assert "401" in note_401
    assert token not in note_401

    outcome_404, payload_404, note_404 = probe_build_endpoint(
        "http://127.0.0.1:8100",
        transport=_make_transport(),
    )
    assert outcome_404 == "unsupported"
    assert payload_404 is None
    assert "404" in note_404

    outcome_500, payload_500, note_500 = probe_build_endpoint(
        "http://127.0.0.1:8100",
        transport=_make_transport(),
    )
    assert outcome_500 == "error"
    assert payload_500 is None
    assert "500" in note_500
    assert all(t.closed for t in transports), "HTTP client transports must close across all response paths"


def test_eyvancore_accelerator_checks_absent_healthy_broken_and_shadowed() -> None:
    absent = inspect_eyvancore_accelerator(find_spec=lambda _name: None)
    assert absent.check_name == EYVANCORE_CHECK_NAME
    assert absent.status == "pass"
    assert absent.mode is BinaryMode.PYTHON_FALLBACK
    assert "pure-Python Scheduler" in absent.detail

    healthy_mod = types.SimpleNamespace(
        __version__="0.0.4",
        __file__="/opt/eyvan/eyvancore.abi3.so",
        schedule=lambda *args, **kwargs: None,
    )
    healthy = inspect_eyvancore_accelerator(
        find_spec=lambda _name: object(),
        import_module=lambda _name: healthy_mod,
    )
    assert healthy.status == "pass"
    assert healthy.mode is BinaryMode.RUST_PYO3
    assert "0.0.4" in healthy.detail

    def _broken_import(_name: str) -> object:
        raise ImportError("symbol not found in flat namespace")

    broken = inspect_eyvancore_accelerator(
        find_spec=lambda _name: object(),
        import_module=_broken_import,
    )
    assert broken.status == "fail"
    assert broken.mode is BinaryMode.DEGRADED
    assert "failed to import" in broken.detail
    assert "reinstall" in broken.remedy

    shadowed = inspect_eyvancore_accelerator(
        find_spec=lambda _name: object(),
        import_module=lambda _name: types.SimpleNamespace(__version__="0.0.4"),
    )
    assert shadowed.status == "warn"
    assert shadowed.mode is BinaryMode.DEGRADED
    assert "no recognized scheduler entrypoint" in shadowed.detail


def test_doctor_service_wires_binary_checks_before_control_plane_reachability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("EYVAN_ARTIFACT_STORE_URI", str(tmp_path / "artifacts"))
    monkeypatch.setattr("eyvan.sdk.commands.doctor.stale_components", lambda **_kwargs: ())
    monkeypatch.setattr("eyvan.sdk.commands.doctor_preflights.shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "eyvan.sdk.commands.doctor_preflights.DEFAULT_GCP_NATIVE_RUNTIME_PROFILE_PATH",
        tmp_path / "absent.json",
    )
    monkeypatch.setattr(doctor_binaries, "default_binary_search_dirs", lambda: (tmp_path,))
    monkeypatch.setattr(doctor_binaries.shutil, "which", lambda _name: None)
    monkeypatch.setattr(doctor_binaries.importlib.util, "find_spec", lambda _name: None)

    def _unreachable(_path: str) -> tp.Any:
        raise ConnectionRefusedError("down")

    session = CliSession(
        client=_FakeClient(_unreachable),
        identity=ClientIdentity(),
        context_store=_NoopStore(),
        context_config=EyvanContextConfig(),
        base_url="http://127.0.0.1:18999",
        org_id="acme",
        project_id="research",
        overrides=ContextOverrides(),
    )

    report = DoctorCommandService(session).report()
    names = [check.name for check in report.checks]

    assert names[0] == SERVER_STARTUP_CHECK
    for expected in BINARY_CHECK_NAMES:
        assert expected in names
        assert names.index(expected) < names.index("control-plane-url")

    outcomes = check_data_plane_binaries(
        search_dirs=(tmp_path,),
        which=lambda _name: None,
        find_spec=lambda _name: None,
    )
    assert tuple(item[0] for item in outcomes) == BINARY_CHECK_NAMES
    assert all(item[1] == "pass" for item in outcomes)

    # A broken native binary must fail the overall doctor report and surface as next_step.
    broken_bin = _write_fake_native(tmp_path / "eyvan-gateway", mode=0o755)
    monkeypatch.setattr(
        doctor_binaries,
        "probe_binary_version",
        lambda _path: (False, "could not execute: Exec format error"),
    )
    broken_report = DoctorCommandService(session).report()
    gw = next(check for check in broken_report.checks if check.name == "binary-eyvan-gateway")
    assert gw.status is CheckStatus.FAIL
    assert str(broken_bin) in gw.remedy
    assert broken_report.ok is False
    assert broken_report.next_step is not None
    assert broken_report.next_step.name == "binary-eyvan-gateway"
