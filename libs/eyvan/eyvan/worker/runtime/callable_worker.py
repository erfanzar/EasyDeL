# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Trusted-cell entry point for a signed callable workload artifact."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from eyvan._internal.subprocess_env import provider_cli_env
from eyvan.worker.runtime import callable_protocol
from eyvan.worker.runtime.callable_protocol import GcsObjectTransfer, UriArtifactTransfer, execute_callable

# Preserve test seams for shared HTTP retry patching.
urllib = callable_protocol.urllib
_ = time


class GcloudStorageTransfer(GcsObjectTransfer):
    """Use the native worker's installed gcloud CLI for GCS object transfer."""

    def read_object(self, bucket_name: str, object_name: str) -> bytes:
        return subprocess.run(
            ["gcloud", "storage", "cat", f"gs://{bucket_name}/{object_name}"],
            check=True,
            capture_output=True,
            env=provider_cli_env(),
        ).stdout

    def write_object(self, bucket_name: str, object_name: str, payload: bytes) -> None:
        with tempfile.NamedTemporaryFile("wb", suffix=".result", delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                ["gcloud", "storage", "cp", str(tmp_path), f"gs://{bucket_name}/{object_name}"],
                check=True,
                capture_output=True,
                env=provider_cli_env(),
            )
        finally:
            tmp_path.unlink(missing_ok=True)


class GcsMetadataTransfer(GcsObjectTransfer):
    """Use the TPU VM's metadata-server identity for GCS JSON API access."""

    _METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"

    def _access_token(self) -> str:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(
            urllib.request.Request(self._METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"}), timeout=10
        ) as resp:
            if resp.headers.get("Metadata-Flavor", "") != "Google":
                raise RuntimeError("the metadata token reply did not identify itself as the Google metadata service")
            return json.loads(resp.read().decode())["access_token"]

    def read_object(self, bucket_name: str, object_name: str) -> bytes:
        url = (
            "https://storage.googleapis.com/storage/v1/b/"
            f"{urllib.parse.quote(bucket_name, safe='')}/o/{urllib.parse.quote(object_name, safe='')}?alt=media"
        )
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Authorization": f"Bearer {self._access_token()}"}), timeout=60
        ) as resp:
            return resp.read()

    def write_object(self, bucket_name: str, object_name: str, payload: bytes) -> None:
        url = (
            "https://storage.googleapis.com/upload/storage/v1/b/"
            f"{urllib.parse.quote(bucket_name, safe='')}/o?uploadType=media"
            f"&name={urllib.parse.quote(object_name, safe='')}"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Authorization": f"Bearer {self._access_token()}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()


def main() -> int:
    """Run a signed callable through the native worker's GCS transport."""
    return execute_callable(
        None, transfer=UriArtifactTransfer(GcsMetadataTransfer(), os.environ), environment=os.environ
    )


if __name__ == "__main__":
    raise SystemExit(main())
