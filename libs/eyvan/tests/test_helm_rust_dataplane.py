# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Contracts for Phase 6 Rust data-plane Helm templates, Dockerfile, and CI workflows."""

from __future__ import annotations

import pathlib

import pytest
import yaml
from test_helm_chart import HELM, _render_chart, _resource

EYVAN_ROOT = pathlib.Path(__file__).resolve().parents[1]
CHART = EYVAN_ROOT / "deploy" / "helm" / "eyvan"


def _values() -> dict:
    return yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))


def test_helm_rust_dataplane_defaults_stay_fail_closed_and_disabled() -> None:
    values = _values()

    assert values["gateway"]["enabled"] is False
    assert values["gateway"]["hpa"]["enabled"] is False
    assert values["gateway"]["ingress"]["enabled"] is False
    assert values["gateway"]["ingress"]["path"] == "/inference"
    assert values["gateway"]["ingress"]["tls"]["enabled"] is False
    assert values["gatewayImage"]["tag"] != "latest"
    assert values["tracker"]["enabled"] is False
    assert values["tracker"]["runtime"] == "rust"
    assert values["tracker"]["binary"] == "eyvan-tracker"
    assert values["tracker"]["storeUri"] == ""


def test_helm_gateway_template_hardening_and_inference_routing_contracts() -> None:
    gateway = (CHART / "templates" / "gateway.yaml").read_text(encoding="utf-8")

    for required in (
        "kind: Deployment",
        "kind: Service",
        "kind: PodDisruptionBudget",
        "kind: HorizontalPodAutoscaler",
        "apiVersion: autoscaling/v2",
        "kind: Ingress",
        "apiVersion: networking.k8s.io/v1",
        "pathType: Prefix",
        "runAsNonRoot: true",
        "allowPrivilegeEscalation: false",
        "readOnlyRootFilesystem: true",
        'drop: ["ALL"]',
        "automountServiceAccountToken: false",
        'command: ["eyvan-gateway"]',
        "--internal-token-file",
        "path: /healthz",
    ):
        assert required in gateway, f"gateway.yaml is missing {required!r}"


def test_helm_tracker_template_supports_rust_and_python_entrypoints() -> None:
    tracker = (CHART / "templates" / "tracker.yaml").read_text(encoding="utf-8")
    helpers = (CHART / "templates" / "_helpers.tpl").read_text(encoding="utf-8")

    assert 'include "eyvan.validateTracker"' in tracker
    assert "tracker.runtime must be either rust or python" in helpers
    assert "tracker.storeUri is required when tracker.enabled=true" in helpers
    assert 'command: ["python", "-m", "eyvan.track.tracker"]' in tracker
    assert "path: /api/v1/tracking/health" in tracker
    assert "EYVAN_TRACKER_TOKEN" in tracker
    assert "readOnlyRootFilesystem: true" in tracker


@pytest.mark.skipif(HELM is None, reason="helm binary is not installed")
def test_real_helm_renders_gateway_hpa_ingress_and_tracker_modes() -> None:
    default_docs = _render_chart()
    assert not any(doc["metadata"]["name"] in {"eyvan-gateway", "eyvan-tracker"} for doc in default_docs)

    gateway_docs = _render_chart(
        "--set",
        "gateway.enabled=true",
        "--set",
        "gateway.hpa.enabled=true",
        "--set",
        "gateway.ingress.enabled=true",
        "--set-string",
        "gateway.ingress.host=inference.example.invalid",
        "--set",
        "tracker.enabled=true",
        "--set-string",
        "tracker.storeUri=gs://tracking-bucket.invalid/eyvan",
    )
    gw_deploy = _resource(gateway_docs, "Deployment", "eyvan-gateway")
    assert "replicas" not in gw_deploy["spec"]
    _resource(gateway_docs, "Service", "eyvan-gateway")
    _resource(gateway_docs, "HorizontalPodAutoscaler", "eyvan-gateway")
    ingress = _resource(gateway_docs, "Ingress", "eyvan-gateway")
    rule = ingress["spec"]["rules"][0]
    assert rule["host"] == "inference.example.invalid"
    assert rule["http"]["paths"][0]["path"] == "/inference"

    tracker_deploy = _resource(gateway_docs, "Deployment", "eyvan-tracker")
    assert tracker_deploy["spec"]["template"]["spec"]["containers"][0]["command"] == ["eyvan-tracker"]

    py_tracker_docs = _render_chart(
        "--set",
        "tracker.enabled=true",
        "--set-string",
        "tracker.runtime=python",
        "--set-string",
        "tracker.storeUri=gs://tracking-bucket.invalid/eyvan",
    )
    py_tracker = _resource(py_tracker_docs, "Deployment", "eyvan-tracker")
    assert py_tracker["spec"]["template"]["spec"]["containers"][0]["command"] == [
        "python",
        "-m",
        "eyvan.track.tracker",
    ]


def test_rust_dataplane_dockerfile_defines_all_locked_targets() -> None:
    dockerfile = (EYVAN_ROOT / "Dockerfile.rust-dataplane").read_text(encoding="utf-8")

    assert "FROM rust:1.93-slim-bookworm AS rust-builder" in dockerfile
    assert "cargo build --release --locked" in dockerfile
    for target in ("AS gateway", "AS tracker", "AS native-worker", "AS control-plane-dataplane"):
        assert target in dockerfile
    for binary in ("eyvan-gateway", "eyvan-tracker", "eyvan-native-worker"):
        assert binary in dockerfile
    assert "COPY pyproject.toml uv.lock ./" in dockerfile
    assert "uv export --locked --no-emit-project --no-dev" in dockerfile
    assert "--require-hashes -r /tmp/requirements-runtime.txt" in dockerfile
    assert "uv pip uninstall uv-build" in dockerfile
    assert ":latest" not in dockerfile


def test_monorepo_workflows_cover_eyvan_rust_ci_and_cross_platform_publish() -> None:
    parents = pathlib.Path(__file__).resolve().parents
    if len(parents) <= 3:
        pytest.skip("monorepo root workflows are absent in a standalone eyvan checkout")
    _MONOREPO_ROOT = parents[3]
    workspace_ci = _MONOREPO_ROOT / ".github" / "workflows" / "workspace-ci.yaml"
    publish = _MONOREPO_ROOT / ".github" / "workflows" / "publish.yaml"
    if not workspace_ci.is_file() or not publish.is_file():
        pytest.skip("monorepo root workflows are absent in a standalone eyvan checkout")

    ci_doc = yaml.safe_load(workspace_ci.read_text(encoding="utf-8"))
    assert "eyvan_rust" in ci_doc["jobs"]["changes"]["outputs"]
    eyvan_rust = ci_doc["jobs"]["eyvan-rust"]
    assert "eyvan_rust == 'true'" in eyvan_rust["if"]
    ci_commands = "\n".join(step.get("run", "") for step in eyvan_rust["steps"])
    assert "cargo fmt" in ci_commands and "--check" in ci_commands
    assert "cargo clippy --locked" in ci_commands and "-D warnings" in ci_commands
    assert "cargo test --locked" in ci_commands
    assert "-p eyvancore --no-default-features" in ci_commands
    assert "test_rust_gateway_parity.py" in ci_commands
    assert "test_rust_tracker_parity.py" in ci_commands
    assert "test_rust_native_worker_parity.py" in ci_commands
    assert "test_eyvancore_scheduler_parity.py" in ci_commands

    pub_doc = yaml.safe_load(publish.read_text(encoding="utf-8"))
    rust_bins = pub_doc["jobs"]["eyvan-rust-binaries"]
    targets = {entry["target"]: entry["bins"] for entry in rust_bins["strategy"]["matrix"]["include"]}
    assert set(targets) == {
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-musl",
    }
    assert "eyvan-gateway" in targets["aarch64-apple-darwin"]
    assert "eyvan-tracker" in targets["aarch64-apple-darwin"]
    assert "eyvan-native-worker" not in targets["aarch64-apple-darwin"]
    for linux_target in ("x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"):
        for binary in ("eyvan-gateway", "eyvan-tracker", "eyvan-native-worker"):
            assert binary in targets[linux_target]

    rust_release = pub_doc["jobs"]["eyvan-rust-release"]
    release_commands = "\n".join(step.get("run", "") for step in rust_release["steps"])
    assert "SHA256SUMS.txt" in release_commands
    assert "eyvan-rust-binaries-manifest.json" in release_commands
    assert "sha256sum -c SHA256SUMS.txt" in release_commands
