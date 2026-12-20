# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Explicit, attempt-scoped restore reports, without network access."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import eyvan
from eyvan.worker.runtime import progress

_URI = "gs://private/étape?signature=secret"
_ENV = {
    "EYVAN_PROGRESS_URL": "https://plane.example/progress",
    "EYVAN_MANAGED_RESULT_TOKEN": "generation-token",
    "EYVAN_ATTEMPT": "3",
    "EYVAN_RESUME_CHECKPOINT_URI": f" {_URI} ",
}


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Mock:
    send = Mock(return_value=(200, b"{}"))
    monkeypatch.setattr(progress, "urlopen_retry", send)
    return send


def test_explicit_restore_only_posts_digest(post: Mock, caplog: pytest.LogCaptureFixture) -> None:
    env = dict(_ENV, EYVAN_DISTRIBUTED_PROCESS_ID="2", EYVAN_DISTRIBUTED_PROCESS_COUNT="4", EYVAN_REPLICA_INDEX="0")
    assert eyvan.resume_checkpoint_uri(env) == _URI
    post.assert_not_called()
    assert eyvan.report_checkpoint_restore(
        f"\t{_URI}\n", step=2**63 - 1, input_state_restored=True, cache_restored=False, environment=env
    )
    post.assert_called_once()
    request = post.call_args.args[0]
    assert request.get_method() == "POST"
    assert request.full_url == env["EYVAN_PROGRESS_URL"]
    assert request.get_header("X-eyvan-artifact-token") == "generation-token"
    assert json.loads(request.data) == {
        "rank": 2,
        "attempt": 3,
        "restore": {
            "checkpoint_uri_sha256": hashlib.sha256(_URI.encode()).hexdigest(),
            "step": 2**63 - 1,
            "input_state_restored": True,
            "cache_restored": False,
        },
    }
    assert "secret" not in str(request.headers) + caplog.text


@pytest.mark.parametrize(("extra", "rank"), [({}, 0), ({"JAX_PROCESS_ID": "1"}, 1)])
def test_default_flags_are_unknown(post: Mock, extra: dict[str, str], rank: int) -> None:
    assert eyvan.report_checkpoint_restore(_URI, step=0, environment=_ENV | extra)
    body = json.loads(post.call_args.args[0].data)
    assert body["rank"] == rank
    assert body["restore"]["step"] == 0
    assert body["restore"]["input_state_restored"] is body["restore"]["cache_restored"] is None


@pytest.mark.parametrize(
    "extra",
    [
        {"EYVAN_PROGRESS_URL": ""},
        {"EYVAN_MANAGED_RESULT_TOKEN": ""},
        {"EYVAN_RESUME_CHECKPOINT_URI": "gs://other"},
        {"EYVAN_ATTEMPT": ""},
        {"EYVAN_ATTEMPT": "0"},
        {"EYVAN_ATTEMPT": "bad"},
        {"EYVAN_DISTRIBUTED_PROCESS_ID": "bad", "JAX_PROCESS_ID": "0"},
        {"JAX_PROCESS_ID": "-1"},
        {"EYVAN_DISTRIBUTED_PROCESS_COUNT": "2", "EYVAN_REPLICA_INDEX": "1"},
        {"EYVAN_DISTRIBUTED_PROCESS_COUNT": "2", "EYVAN_DISTRIBUTED_PROCESS_ID": "2"},
    ],
)
def test_no_report_without_valid_context(post: Mock, extra: dict[str, str]) -> None:
    assert eyvan.report_checkpoint_restore(_URI, step=1, environment=_ENV | extra) is False
    post.assert_not_called()


def test_receipt_is_not_a_resume_hint(post: Mock, tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"checkpoint_uri": _URI}))
    env = dict(_ENV, EYVAN_CHECKPOINT_RECEIPT_PATH=str(receipt))
    del env["EYVAN_RESUME_CHECKPOINT_URI"]
    assert eyvan.resume_checkpoint_uri(env) == _URI
    assert not eyvan.report_checkpoint_restore(_URI, step=1, environment=env)
    post.assert_not_called()


@pytest.mark.parametrize("step", [-1, 2**63, True, 1.0, "1"])
def test_strict_step(post: Mock, step) -> None:
    with pytest.raises(ValueError, match="step"):
        eyvan.report_checkpoint_restore(_URI, step=step, environment=_ENV)
    post.assert_not_called()


@pytest.mark.parametrize("flags", [{"input_state_restored": 1}, {"cache_restored": "false"}])
def test_strict_flags(post: Mock, flags) -> None:
    with pytest.raises(ValueError, match="restored"):
        eyvan.report_checkpoint_restore(_URI, step=1, environment=_ENV, **flags)
    post.assert_not_called()


def test_transport_failure_is_private_and_nonfatal(post: Mock, caplog: pytest.LogCaptureFixture) -> None:
    post.side_effect = TimeoutError(_URI)
    assert eyvan.report_checkpoint_restore(_URI, step=1, environment=_ENV) is False
    post.assert_called_once()
    assert "secret" not in caplog.text
