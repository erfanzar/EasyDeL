# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Execute a trusted callable in an Eyvan OCI workload image without Eyvan imports."""

from __future__ import annotations

import os
import typing as tp

if tp.TYPE_CHECKING or __package__:
    from .callable_protocol import GcsObjectTransfer, UriArtifactTransfer, execute_callable
else:
    from callable_protocol import GcsObjectTransfer, UriArtifactTransfer, execute_callable


class _GcsBlob(tp.Protocol):
    def download_as_bytes(self) -> bytes: ...
    def upload_from_string(self, data: bytes, *, content_type: str) -> None: ...


class _GcsBucket(tp.Protocol):
    def blob(self, blob_name: str) -> _GcsBlob: ...


class _GcsClient(tp.Protocol):
    def bucket(self, bucket_name: str) -> _GcsBucket: ...


class GoogleCloudStorageTransfer(GcsObjectTransfer):
    """Use the VM's Application Default Credentials without mounting host credentials."""

    def __init__(self) -> None:
        self._client: _GcsClient | None = None

    def _storage_client(self) -> _GcsClient:
        if self._client is None:
            try:
                from google.cloud import storage
            except ImportError as exc:
                raise RuntimeError(
                    "Eyvan OCI GCS callable artifacts require google-cloud-storage in the workload image"
                ) from exc
            self._client = tp.cast(_GcsClient, storage.Client())
        return self._client

    def read_object(self, bucket_name: str, object_name: str) -> bytes:
        payload = self._storage_client().bucket(bucket_name).blob(object_name).download_as_bytes()
        if not isinstance(payload, bytes):
            raise RuntimeError("GCS callable artifact download returned non-bytes data")
        return payload

    def write_object(self, bucket_name: str, object_name: str, payload: bytes) -> None:
        self._storage_client().bucket(bucket_name).blob(object_name).upload_from_string(
            payload, content_type="application/octet-stream"
        )


def main(argv: tp.Sequence[str] | None = None) -> int:
    """Run a signed callable artifact inside the OCI workload runtime."""

    return execute_callable(
        argv,
        transfer=UriArtifactTransfer(GoogleCloudStorageTransfer(), os.environ),
        environment=os.environ,
    )


if __name__ == "__main__":
    raise SystemExit(main())
