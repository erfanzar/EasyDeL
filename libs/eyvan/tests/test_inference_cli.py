# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Click CLI tests for ``eyvan inference`` deployment commands."""

from __future__ import annotations

import json
import typing as tp

import pytest
from click.testing import CliRunner

from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.commands.inference import inference
from eyvan.sdk.commands.state import CliSession, ContextOverrides
from eyvan.sdk.contexts import EyvanContextConfig, FileContextStore

pytestmark = pytest.mark.fast


class _RecordingClient:
    def __init__(self, responses: dict[tuple[str, str], tp.Any]) -> None:
        self.calls: list[tuple[str, str, dict[str, tp.Any] | None, dict[str, tp.Any] | None]] = []
        self._responses = responses

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, tp.Any] | None = None,
        json: dict[str, tp.Any] | None = None,
    ) -> tp.Any:
        self.calls.append((method, path, params, json))
        return self._responses.get((method, path), {"ok": True})


def _make_session(client: _RecordingClient) -> CliSession:
    return CliSession(
        client=tp.cast(tp.Any, client),
        identity=ClientIdentity(token="test-token"),
        context_store=FileContextStore(),
        context_config=EyvanContextConfig(),
        base_url="http://127.0.0.1:8080",
        org_id="org-a",
        project_id="proj-a",
        overrides=ContextOverrides(),
    )


def test_inference_cli_deploy_scale_drain_rotate_delete() -> None:
    client = _RecordingClient(
        {
            ("POST", "/api/v1/inference/deployments"): {
                "deployment": {"id": "inf_01", "slug": "qwen3-v6e8"},
                "api_key": "eyv_inf_secret",
            },
            ("GET", "/api/v1/inference/deployments"): [{"deployment": {"id": "inf_01"}}],
            ("POST", "/api/v1/inference/deployments/inf_01/scale"): {"id": "inf_01", "desired_replicas": 8},
            ("POST", "/api/v1/inference/deployments/inf_01/api-key/rotate"): {
                "deployment_id": "inf_01",
                "api_key": "eyv_inf_new",
            },
            ("POST", "/api/v1/inference/deployments/inf_01/replicas/wl_1/drain"): {
                "replica_id": "wl_1",
                "state": "draining",
            },
        }
    )
    session = _make_session(client)
    runner = CliRunner()

    res = runner.invoke(
        inference,
        [
            "deploy",
            "--slug",
            "qwen3-v6e8",
            "--model",
            "Qwen/Qwen3.8-27B",
            "--shape",
            "v6e-8",
            "--zones",
            "us-central2-b,us-east5-b",
            "--replicas",
            "4",
            "--max-replicas",
            "8",
            "--hot-standby",
            "1",
            "--max-model-len",
            "262144",
            "--max-num-seqs",
            "8",
            "--compilation-cache-uri",
            "gs://bucket/jax_cc",
        ],
        obj=session,
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["deployment"]["id"] == "inf_01"
    method, path, _, body = client.calls[-1]
    assert (method, path) == ("POST", "/api/v1/inference/deployments")
    assert body is not None
    assert body["capacity_policy"]["zones"] == ["us-central2-b", "us-east5-b"]
    assert body["capacity_policy"]["capacity_class"] == "spot"
    assert body["drain_policy"]["hot_standby_replicas"] == 1
    assert body["autoscale_policy"]["target_replicas"] == 4
    assert body["engine_spec"]["compilation_cache_uri"] == "gs://bucket/jax_cc"

    assert runner.invoke(inference, ["list"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["scale", "inf_01", "--replicas", "8"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["rotate-key", "inf_01"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["drain-replica", "inf_01", "wl_1", "--reason", "test"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["pause", "inf_01"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["resume", "inf_01"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["decisions", "inf_01", "--limit", "10"], obj=session).exit_code == 0
    assert runner.invoke(inference, ["delete", "inf_01"], obj=session).exit_code == 0
    assert client.calls[-1][:2] == ("DELETE", "/api/v1/inference/deployments/inf_01")


def test_inference_cli_deploy_with_elarge_config_and_os_cc_flags(tmp_path: tp.Any) -> None:
    elarge_file = tmp_path / "serve.yaml"
    elarge_file.write_text(
        "config:\n"
        "  model:\n"
        "    name_or_path: Qwen/Qwen3-30B-A3B\n"
        "  sharding:\n"
        "    axis_dims: [1, 1, 1, 1, 8, 1]\n"
        "actions:\n"
        "  - serve:\n"
        "      port: 8001\n",
        encoding="utf-8",
    )
    env_file = tmp_path / "cc.env"
    env_file.write_text(
        "# Compilation cache env\n"
        "JAX_COMPILATION_CACHE_DIR=gs://from-file/cc\n"
        "export EJKERNEL_COMPILE_CACHE_DIR='/mnt/cc/ejit'\n",
        encoding="utf-8",
    )
    client = _RecordingClient(
        {
            ("POST", "/api/v1/inference/deployments"): {
                "deployment": {"id": "inf_02", "slug": "elarge-cli"},
                "api_key": "eyv_inf_secret_cli_key",
            }
        }
    )
    session = _make_session(client)
    runner = CliRunner()

    res = runner.invoke(
        inference,
        [
            "deploy",
            "--slug",
            "elarge-cli",
            "--elarge-config",
            str(elarge_file),
            "--shape",
            "v6e-8",
            "--env-file",
            str(env_file),
            "-e",
            "JAX_COMPILATION_CACHE_DIR=gs://explicit-override/cc",
            "-e",
            "XLA_FLAGS=--xla_tpu_scoped_vmem_limit_kib=98304",
            "--secret",
            "HF_TOKEN=gcp-secret://projects/p/secrets/hf/versions/latest",
        ],
        obj=session,
    )
    assert res.exit_code == 0, res.output
    _, _, _, body = client.calls[-1]
    assert body is not None
    spec = body["engine_spec"]
    assert "model" not in spec
    assert spec["elarge_config"]["config"]["model"]["name_or_path"] == "Qwen/Qwen3-30B-A3B"
    assert spec["environment"] == {
        "JAX_COMPILATION_CACHE_DIR": "gs://explicit-override/cc",
        "EJKERNEL_COMPILE_CACHE_DIR": "/mnt/cc/ejit",
        "XLA_FLAGS": "--xla_tpu_scoped_vmem_limit_kib=98304",
    }
    assert spec["secret_mounts"] == {"HF_TOKEN": "gcp-secret://projects/p/secrets/hf/versions/latest"}
