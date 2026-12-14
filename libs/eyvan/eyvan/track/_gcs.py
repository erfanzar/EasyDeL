# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Standard-library GCS JSON API access for immutable tracking segments."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import typing as tp
from contextlib import suppress
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from eyvan.track._format import ensure
from eyvan.track._store import (
    MAX_OBJECT_BYTES,
    SegmentConflictError,
    TrackingSizeLimitError,
    TrackingStoreError,
    _read_bounded,
    validate_key,
)

Transport = tp.Callable[[str, str, dict[str, str], bytes | None], tuple[int, tp.Mapping[str, str], bytes]]
TokenProvider = tp.Callable[[], str]
_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
_API_ROOT = "https://storage.googleapis.com"
_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: tp.Any, code: int, msg: str, headers: tp.Any, newurl: str) -> None:
        return None


def _urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None
) -> tuple[int, tp.Mapping[str, str], bytes]:
    req = Request(url, data=body, headers=headers, method=method)
    try:
        with build_opener(_NoRedirect()).open(req, timeout=30) as resp:
            return resp.status, dict(resp.headers.items()), _read_bounded(resp)
    except HTTPError as err:
        with err:
            return err.code, dict(err.headers.items()), _read_bounded(err)


class GcsTrackingStore:
    """Create-only tracking store rooted at ``gs://bucket/prefix``."""

    def __init__(
        self, uri: str, *, token_provider: TokenProvider | None = None, transport: Transport | None = None
    ) -> None:
        parsed = urlsplit(uri)
        ok = (
            parsed.scheme == "gs" and bool(_BUCKET_RE.fullmatch(parsed.netloc)) and not (parsed.query or parsed.fragment)
        )
        ensure(ok, "tracking GCS URI must be gs://bucket with an optional relative prefix")
        self._bucket = parsed.netloc
        self._prefix = validate_key(unquote(parsed.path).lstrip("/"), allow_empty=True)
        self._transport = transport or _urllib_transport
        self._token_provider = token_provider or self._metadata_token
        self._token_lock = threading.Lock()
        self._cached_token = None
        self._token_expires_at = 0.0

    @property
    def root(self) -> str:
        return f"gs://{self._bucket}" + (f"/{quote(self._prefix, safe='/')}" if self._prefix else "")

    def _request(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None = None
    ) -> tuple[int, tp.Mapping[str, str], bytes]:
        try:
            status, resp_headers, payload = self._transport(method, url, headers, body)
            ensure(len(payload) <= MAX_OBJECT_BYTES, "GCS response exceeds byte limit", TrackingSizeLimitError)
            return status, resp_headers, payload
        except TrackingSizeLimitError:
            raise
        except Exception:
            raise TrackingStoreError("tracking GCS HTTP request failed") from None

    def _metadata_token(self) -> str:
        with self._token_lock:
            now = time.monotonic()
            if self._cached_token is not None and now < self._token_expires_at:
                return self._cached_token
            status, _, body = self._request("GET", _METADATA_URL, {"Metadata-Flavor": "Google"})
            ensure(status == 200, f"tracking GCS metadata token request returned HTTP {status}", TrackingStoreError)
            try:
                rec = json.loads(body)
                token = rec["access_token"]
                exp = float(rec["expires_in"])
                ensure(isinstance(token, str) and bool(token) and math.isfinite(exp) and exp > 0, "invalid")
            except (KeyError, TypeError, ValueError, UnicodeError):
                raise TrackingStoreError("tracking GCS metadata service returned an invalid token response") from None
            self._cached_token = token
            self._token_expires_at = now + exp - min(60.0, exp / 10)
            return token

    def _headers(self) -> dict[str, str]:
        try:
            token = self._token_provider()
            ensure(isinstance(token, str) and bool(token) and "\r" not in token and "\n" not in token, "invalid")
        except Exception:
            raise TrackingStoreError("could not obtain a tracking GCS access token") from None
        return {"Authorization": f"Bearer {token}"}

    def _name(self, key: str) -> str:
        k = validate_key(key)
        return f"{self._prefix}/{k}" if self._prefix else k

    def put(self, key: str, data: bytes) -> None:
        """Create a segment, accepting a replay only when its bytes are identical."""
        q = urlencode({"uploadType": "media", "name": self._name(key), "ifGenerationMatch": "0"})
        url = f"{_API_ROOT}/upload/storage/v1/b/{quote(self._bucket, safe='')}/o?{q}"
        status, _, _ = self._request("POST", url, {**self._headers(), "Content-Type": "application/octet-stream"}, data)
        if 200 <= status < 300 or (status == 412 and self.get(key) == data):
            return
        ensure(status != 412, "tracking segment already exists with different content", SegmentConflictError)
        raise TrackingStoreError(f"tracking GCS upload returned HTTP {status}")

    def get(self, key: str) -> bytes:
        """Read object bytes; missing objects raise ``FileNotFoundError``."""
        url = f"{_API_ROOT}/storage/v1/b/{quote(self._bucket, safe='')}/o/{quote(self._name(key), safe='')}?alt=media"
        status, _, body = self._request("GET", url, self._headers())
        ensure(status != 404, key, FileNotFoundError)
        ensure(status == 200, f"tracking GCS download returned HTTP {status}", TrackingStoreError)
        return body

    def list(self, prefix: str = "") -> list[str]:
        """List relative keys recursively below a directory prefix, with pagination."""
        rel = validate_key(prefix, allow_empty=True)
        root_p = f"{self._prefix}/" if self._prefix else ""
        obj_p = root_p + (f"{rel}/" if rel else "")
        keys = set()
        page_token = ""
        seen = set()
        while True:
            params = {"prefix": obj_p, **({"pageToken": page_token} if page_token else {})}
            url = f"{_API_ROOT}/storage/v1/b/{quote(self._bucket, safe='')}/o?{urlencode(params)}"
            status, _, body = self._request("GET", url, self._headers())
            ensure(status == 200, f"tracking GCS listing returned HTTP {status}", TrackingStoreError)
            try:
                rec = json.loads(body)
                for item in rec.get("items", []):
                    nm = item["name"]
                    if isinstance(nm, str) and nm.startswith(obj_p) and not nm.endswith("/"):
                        with suppress(ValueError):
                            keys.add(validate_key(nm[len(root_p) :]))
                page_token = rec.get("nextPageToken", "")
                ensure(isinstance(page_token, str) and page_token not in seen, "invalid")
            except (KeyError, AttributeError, TypeError, ValueError, UnicodeError):
                raise TrackingStoreError("tracking GCS listing returned an invalid response") from None
            if not page_token:
                return sorted(keys)
            seen.add(page_token)


__all__ = ("GcsTrackingStore",)
