# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Trusted-cell entry point for a signed callable workload artifact."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

from eyvan.worker.runtime import callable_protocol
from eyvan.worker.runtime.callable_protocol import GcsObjectTransfer, UriArtifactTransfer, execute_callable

# Preserve test seams for shared HTTP retry patching.
urllib = callable_protocol.urllib
_ = time


class GcsMetadataTransfer(GcsObjectTransfer):
    """Use the TPU VM's metadata-server identity for GCS JSON API access."""

    _METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"

    def _access_token(self) -> str:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(self._METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
        with opener.open(req, timeout=10) as resp:
            if resp.headers.get("Metadata-Flavor", "") != "Google":
                raise RuntimeError("the metadata token reply did not identify itself as the Google metadata service")
            return json.loads(resp.read().decode())["access_token"]

    def read_object(self, bucket_name: str, object_name: str) -> bytes:
        b = urllib.parse.quote(bucket_name, safe="")
        o = urllib.parse.quote(object_name, safe="")
        url = f"https://storage.googleapis.com/storage/v1/b/{b}/o/{o}?alt=media"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._access_token()}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def write_object(self, bucket_name: str, object_name: str, payload: bytes) -> None:
        b = urllib.parse.quote(bucket_name, safe="")
        o = urllib.parse.quote(object_name, safe="")
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o?uploadType=media&name={o}"
        hdrs = {"Authorization": f"Bearer {self._access_token()}", "Content-Type": "application/octet-stream"}
        with urllib.request.urlopen(
            urllib.request.Request(url, data=payload, headers=hdrs, method="POST"), timeout=60
        ) as resp:
            resp.read()


def main() -> int:
    """Run a signed callable through the native worker's GCS transport."""
    return execute_callable(
        None, transfer=UriArtifactTransfer(GcsMetadataTransfer(), os.environ), environment=os.environ
    )


if __name__ == "__main__":
    raise SystemExit(main())
