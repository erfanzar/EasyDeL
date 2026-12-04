# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Integrity and confinement behavior of the native artifact stores."""

from __future__ import annotations

import subprocess
import typing as tp
from pathlib import Path

import pytest

from eyvan.artifacts import GCSArtifactStore, GcsCommandError, LocalArtifactStore
from eyvan.worker.runtime.callables import dump_callable


def _add(left: int, right: int = 1) -> int:
    return left + right


class FakeGcloudRunner:
    """In-memory ``gcloud storage`` double used by the GCS store tests."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls: list[list[str]] = []

    def __call__(
        self,
        args: tp.Sequence[str],
        *,
        check: bool,
        capture_output: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        command = list(args)
        self.calls.append(command)
        uri = command[-1]
        if command[2:4] == ["objects", "describe"]:
            return subprocess.CompletedProcess(command, 0 if uri in self.objects else 1, stdout=b"", stderr=b"")
        if command[2] == "cp":
            self.objects[uri] = Path(command[-2]).read_bytes()
            return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")
        if command[2] == "cat":
            return subprocess.CompletedProcess(command, 0, stdout=self.objects[uri], stderr=b"")
        raise AssertionError(command)


def test_local_store_round_trips_a_put_within_the_root(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = dump_callable(_add)

    reference = store.put(artifact)

    assert store.read(reference.uri) == artifact.payload


def test_local_read_is_confined_to_the_store_root(tmp_path) -> None:
    root = tmp_path / "artifacts"
    store = LocalArtifactStore(root)
    store.put(dump_callable(_add))
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"foreign-bytes")

    with pytest.raises(ValueError, match="escapes the store root"):
        store.read(str(outside))
    with pytest.raises(ValueError, match="escapes the store root"):
        store.read(outside.as_uri())
    with pytest.raises(ValueError, match="escapes the store root"):
        store.read(str(root / "callables" / ".." / ".." / "outside.bin"))


def test_local_read_rejects_symlinks_escaping_the_root(tmp_path) -> None:
    root = tmp_path / "artifacts"
    store = LocalArtifactStore(root)
    store.put(dump_callable(_add))
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"foreign-bytes")
    (root / "callables" / "link.bin").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes the store root"):
        store.read(str(root / "callables" / "link.bin"))


def test_local_read_still_rejects_gcs_uris(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="cannot read GCS URIs"):
        store.read("gs://bucket/object.pkl")


def test_gcs_put_uploads_once_and_verifies_a_preexisting_object() -> None:
    runner = FakeGcloudRunner()
    store = GCSArtifactStore("gs://artifacts/eyvan", runner=runner)
    artifact = dump_callable(_add)

    first = store.put(artifact)
    second = store.put(artifact)

    assert second == first
    assert sum(command[2] == "cp" for command in runner.calls) == 1
    assert sum(command[2] == "cat" for command in runner.calls) == 1
    assert store.read(first.uri) == artifact.payload


def test_gcs_put_rejects_a_corrupted_preexisting_object() -> None:
    runner = FakeGcloudRunner()
    store = GCSArtifactStore("gs://artifacts/eyvan", runner=runner)
    artifact = dump_callable(_add)
    uri = f"gs://artifacts/eyvan/callables/{artifact.sha256}.pkl"
    runner.objects[uri] = b"tampered-payload"

    with pytest.raises(ValueError, match="invalid digest"):
        store.put(artifact)
    assert not any(command[2] == "cp" for command in runner.calls)


def test_a_failed_upload_reports_what_gcloud_said() -> None:
    """A swallowed CLI stderr turned every upload failure into a mystery.

    ``subprocess`` captured gcloud's diagnostic and ``CalledProcessError``
    buried it, so a user's traceback said "exit status 1" and nothing else --
    credentials, quota, and network blips all looked identical. The store now
    refuses to report a CLI failure without the CLI's own words for it.
    """

    class FailingRunner(FakeGcloudRunner):
        """Describe says the object is absent; the upload then fails."""

        def __call__(self, args, *, check, capture_output):
            command = list(args)
            if command[2] == "cp" and check:
                raise subprocess.CalledProcessError(
                    returncode=1,
                    cmd=command,
                    stderr=b"ERROR: (gcloud.storage.cp) Your credentials are not valid.\n",
                )
            return super().__call__(args, check=check, capture_output=capture_output)

    store = GCSArtifactStore("gs://artifacts/eyvan", runner=FailingRunner())

    with pytest.raises(GcsCommandError, match="Your credentials are not valid") as caught:
        store.put(dump_callable(_add))

    message = str(caught.value)
    assert "gcloud storage cp" in message, "the failing command must be named"
    assert "exit status 1" in message


def test_a_failed_read_reports_what_gcloud_said() -> None:
    class FailingRunner(FakeGcloudRunner):
        def __call__(self, args, *, check, capture_output):
            command = list(args)
            if command[2] == "cat" and check:
                raise subprocess.CalledProcessError(
                    returncode=1,
                    cmd=command,
                    stderr=b"ERROR: (gcloud.storage.cat) No such object: bucket/x\n",
                )
            return super().__call__(args, check=check, capture_output=capture_output)

    store = GCSArtifactStore("gs://artifacts/eyvan", runner=FailingRunner())

    with pytest.raises(GcsCommandError, match="No such object"):
        store.read("gs://artifacts/eyvan/callables/missing.pkl")


def test_a_silent_cli_failure_says_it_printed_nothing() -> None:
    class SilentRunner(FakeGcloudRunner):
        def __call__(self, args, *, check, capture_output):
            command = list(args)
            if command[2] == "cp" and check:
                raise subprocess.CalledProcessError(returncode=1, cmd=command, stderr=None)
            return super().__call__(args, check=check, capture_output=capture_output)

    store = GCSArtifactStore("gs://artifacts/eyvan", runner=SilentRunner())

    with pytest.raises(GcsCommandError, match="printed nothing to stderr"):
        store.put(dump_callable(_add))


def test_gcs_http_put_reuses_token_verifies_metadata_and_reads_without_spawning_gcloud() -> None:
    import base64
    import hashlib
    from urllib.parse import unquote

    import httpx

    objects: dict[str, bytes] = {}
    calls: list[tuple[str, str, str | None]] = []
    tokens = iter(("tok-1", "tok-2"))

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.headers.get("Authorization")))
        if request.method == "GET" and request.url.path.startswith("/storage/v1/b/artifacts/o/"):
            name = unquote(request.url.path.removeprefix("/storage/v1/b/artifacts/o/"))
            if name not in objects:
                return httpx.Response(404, json={"error": {"message": "No such object"}})
            payload = objects[name]
            if request.url.params.get("alt") == "media":
                return httpx.Response(200, content=payload)
            return httpx.Response(
                200,
                json={
                    "name": name,
                    "size": str(len(payload)),
                    "md5Hash": base64.b64encode(hashlib.md5(payload).digest()).decode("ascii"),
                },
            )
        if request.method == "POST" and request.url.path == "/upload/storage/v1/b/artifacts/o":
            name = request.url.params["name"]
            if request.url.params.get("ifGenerationMatch") == "0" and name in objects:
                return httpx.Response(412, json={"error": {"message": "Precondition failed"}})
            payload = request.content
            objects[name] = payload
            return httpx.Response(
                200,
                json={
                    "name": name,
                    "size": str(len(payload)),
                    "md5Hash": base64.b64encode(hashlib.md5(payload).digest()).decode("ascii"),
                },
            )
        raise AssertionError((request.method, str(request.url)))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: next(tokens), http_client=client)
    artifact = dump_callable(_add)

    first = store.put(artifact)
    second = store.put(artifact)
    assert second == first
    assert store.read(first.uri) == artifact.payload
    # Only one token minted for the whole put + deduped put + read sequence.
    assert all(auth == "Bearer tok-1" for _, _, auth in calls)
    # Second put checked metadata only (no media download or re-upload).
    assert sum(method == "POST" for method, _, _ in calls) == 1
    assert sum("alt=media" in url for _, url, _ in calls) == 1
    client.close()


def test_gcs_http_refreshes_expired_token_on_401_and_handles_412_race() -> None:
    import base64
    import hashlib
    from urllib.parse import unquote

    import httpx

    artifact = dump_callable(_add)
    expected_name = f"eyvan/callables/{artifact.sha256}.pkl"
    expected_md5 = base64.b64encode(hashlib.md5(artifact.payload).digest()).decode("ascii")
    minted: list[str] = []
    tokens = iter(("stale-token", "fresh-token"))
    stat_count = 0

    def next_token() -> str:
        tok = next(tokens)
        minted.append(tok)
        return tok

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal stat_count
        if request.headers.get("Authorization") == "Bearer stale-token":
            return httpx.Response(401, json={"error": {"message": "Invalid Credentials"}})
        if request.method == "GET":
            name = unquote(request.url.path.removeprefix("/storage/v1/b/artifacts/o/"))
            assert name == expected_name
            stat_count += 1
            if stat_count == 1:
                return httpx.Response(404, json={"error": {"message": "Not Found"}})
            return httpx.Response(
                200,
                json={"name": name, "size": str(len(artifact.payload)), "md5Hash": expected_md5},
            )
        if request.method == "POST":
            return httpx.Response(412, json={"error": {"message": "Precondition failed"}})
        raise AssertionError((request.method, str(request.url)))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=next_token, http_client=client)

    stored = store.put(artifact)
    assert stored.uri == f"gs://artifacts/{expected_name}"
    assert minted == ["stale-token", "fresh-token"]
    assert stat_count == 2
    client.close()


def test_gcs_http_rejects_corrupted_remote_metadata_without_uploading() -> None:
    import base64
    import hashlib

    import httpx

    artifact = dump_callable(_add)
    tampered = b"corrupted"
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        if request.method == "POST":
            posts += 1
        return httpx.Response(
            200,
            json={
                "name": f"eyvan/callables/{artifact.sha256}.pkl",
                "size": str(len(tampered)),
                "md5Hash": base64.b64encode(hashlib.md5(tampered).digest()).decode("ascii"),
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: "tok", http_client=client)

    with pytest.raises(ValueError, match="invalid digest"):
        store.put(artifact)
    assert posts == 0
    client.close()


def test_gcs_http_falls_back_to_cli_when_no_token_is_available(monkeypatch) -> None:
    from eyvan import artifacts as artifacts_mod

    called: list[list[str]] = []

    def fake_run(args, *, check, capture_output, env):
        del check, capture_output, env
        called.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout=b"from-cli", stderr=b"")

    monkeypatch.setattr(artifacts_mod.subprocess, "run", fake_run)
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: None)

    assert store.read("gs://artifacts/eyvan/results/call-1.result") == b"from-cli"
    assert called == [["gcloud", "storage", "cat", "gs://artifacts/eyvan/results/call-1.result"]]


def test_gcs_http_falls_back_to_cli_on_403_and_503_without_refreshing_token_on_403(monkeypatch) -> None:
    import httpx

    from eyvan import artifacts as artifacts_mod

    statuses = iter((403, 503))
    minted = 0
    cli_calls: list[list[str]] = []

    def next_token() -> str:
        nonlocal minted
        minted += 1
        return f"tok-{minted}"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), json={"error": {"message": "fallback"}})

    def fake_run(args, *, check, capture_output, env):
        del check, capture_output, env
        cli_calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout=b"cli-bytes", stderr=b"")

    monkeypatch.setattr(artifacts_mod.subprocess, "run", fake_run)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=next_token, http_client=client)

    assert store.read("gs://artifacts/eyvan/results/r1.result") == b"cli-bytes"
    assert store.read("gs://artifacts/eyvan/results/r2.result") == b"cli-bytes"
    assert minted == 1  # 403/503 never clobbered the cached token with an unnecessary refresh.
    assert len(cli_calls) == 2
    client.close()


def test_gcs_http_non_json_stat_falls_back_to_sha256_verification() -> None:
    import httpx

    artifact = dump_callable(_add)
    seen_media_read = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_media_read
        if request.url.params.get("alt") == "media":
            seen_media_read = True
            return httpx.Response(200, content=artifact.payload)
        return httpx.Response(200, content=b"<html>proxy</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: "tok", http_client=client)
    stored = store.put(artifact)
    assert stored.sha256 == artifact.sha256
    assert seen_media_read is True
    client.close()


def test_gcs_store_close_closes_owned_client_but_not_external_client() -> None:
    import httpx

    with GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: "tok") as owned:
        created = owned._client()
        assert created.is_closed is False
    assert created.is_closed is True

    external = httpx.Client()
    try:
        with GCSArtifactStore("gs://artifacts/eyvan", token_source=lambda: "tok", http_client=external):
            pass
        assert external.is_closed is False
    finally:
        external.close()
