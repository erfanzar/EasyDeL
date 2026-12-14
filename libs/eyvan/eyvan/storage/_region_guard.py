# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure-stdlib cross-region GCS transfer locality engine and live runtime guard.

Zero third-party and zero ``eyvan.*`` imports so this file can be imported as
``eyvan.storage._region_guard`` or staged standalone as ``eyvan_region_guard.py``
next to ``sitecustomize.py`` (even unregistered in ``sys.modules``).
"""

import http.client
import importlib.abc
import importlib.machinery
import inspect
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import typing as tp
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass

CROSS_REGION_TRANSFER_BANNED_EXIT_CODE = 95
CROSS_REGION_TRANSFER_BANNED_MARKER = "eyvan-cross-region-transfer-banned"
CROSS_REGION_TRANSFER_BANNED_REASON = "cross-region-transfer-banned"
CROSS_REGION_POLICY_ENV = "EYVAN_CROSS_REGION_POLICY"
HOST_REGION_ENV = "EYVAN_HOST_REGION"
CROSS_REGION_ALLOWED_BUCKETS_ENV = "EYVAN_CROSS_REGION_ALLOWED_BUCKETS"
CROSS_REGION_ALLOW_MULTIREGION_ENV = "EYVAN_CROSS_REGION_ALLOW_MULTIREGION"
CROSS_REGION_KILL_ENV = "EYVAN_CROSS_REGION_KILL"

_VALID_POLICIES = frozenset("allow warn ban".split())
_DENY_ON_UNKNOWN = frozenset("ban deny block reject".split())
_METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
_GCS_BUCKET_API_TEMPLATE = (
    "https://storage.googleapis.com/storage/v1/b/{bucket}?fields=location,locationType,customPlacementConfig"
)
_DEFAULT_METADATA_TIMEOUT_S = 1.5
_DEFAULT_LOOKUP_TIMEOUT_S = 5.0
_MAX_METADATA_RESPONSE_BYTES = 256 * 1024

_ZONE_RE = re.compile(r"^([a-z]+-[a-z]+[0-9]+)-[a-z][a-z0-9]*$")
_REGION_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")
_BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_GCS_URI_RE = re.compile(r"(?:gs|gcs)://([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])(?:/[^\s'\"`,;)\]}<>|&]*)?", re.IGNORECASE)
_GCS_HTTP_URL_RE = re.compile(
    r"https?://(?:(?:[a-z0-9][a-z0-9._-]{0,127}\.)?(?:storage|www|storage-download)\.googleapis\.com|"
    r"[a-z]+-[a-z]+[0-9]+-storage\.googleapis\.com|storage\.cloud\.google\.com)[^\s'\"`,;)\]}<>|&]*",
    re.IGNORECASE,
)
_GCS_JSON_API_BUCKET_RE = re.compile(r"^/(?:(?:upload|download)/)?storage/v\d+/b/([^/?#]+)(?:/|$)")
_GCS_META_PATH_RE = re.compile(r"/storage/v\d+/b/[^/?#]+/?")
_GCS_REGIONAL_HOST_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-storage\.googleapis\.com$")
_RCLONE_GCS_REMOTE_RE = re.compile(
    r"(?:^|[\s'\"])(?::gcs|gcs):([a-z0-9][a-z0-9._-]{1,61}[a-z0-9])(?:/[^\s'\"`,;)\]}<>|&]*)?", re.IGNORECASE
)

_GCS_PATH_HOSTS = frozenset(
    "storage.googleapis.com storage.cloud.google.com mtls.storage.googleapis.com storage-download.googleapis.com".split()
)
_GCS_API_HOSTS = _GCS_PATH_HOSTS | {"www.googleapis.com"}
_GCS_RESERVED_FIRST_SEGMENTS = frozenset("storage upload download batch b o favicon.ico robots.txt".split())
_PREDEFINED_DUAL_REGIONS: dict[str, frozenset[str]] = {
    "nam4": frozenset(("us-central1", "us-east1")),
    "eur4": frozenset(("europe-north1", "europe-west4")),
    "eur5": frozenset(("europe-west1", "europe-west2")),
    "eur7": frozenset(("europe-west1", "europe-west4")),
    "eur8": frozenset(("europe-west3", "europe-west6")),
    "asia1": frozenset(("asia-northeast1", "asia-northeast2")),
}
_MULTI_REGION_PREFIXES: dict[str, tuple[str, ...]] = {"us": ("us-",), "eu": ("europe-",), "asia": ("asia-",)}
_WATCHED_MODULES = frozenset(("tensorstore", "gcsfs"))
_GCSFS_HOOKED_METHODS = ("open", "_call", "get", "put", "cat", "pipe")
_SHELL_EXECUTABLES = frozenset("sh bash zsh dash".split())
_WRAPPER_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset("-u --unset -C --chdir -S --split-string".split()),
    "timeout": frozenset("-k --kill-after -s --signal".split()),
    "nice": frozenset("-n --adjustment".split()),
    "stdbuf": frozenset("-i -o -e --input --output --error".split()),
    "nohup": frozenset(),
    "time": frozenset(),
}

terminate_on_violation: Callable[[int], tp.NoReturn] = os._exit
_Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, Mapping[str, str], bytes]]


@dataclass(frozen=True, slots=True)
class BucketLocation:
    """Resolved GCS bucket location metadata."""

    bucket: str
    location: str
    location_type: str = "unknown"
    data_locations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        cleaned = tuple(i.strip().lower() for i in self.data_locations if isinstance(i, str) and i.strip())
        object.__setattr__(self, "bucket", self.bucket.strip().lower())
        object.__setattr__(self, "location", self.location.strip().lower())
        object.__setattr__(self, "location_type", self.location_type.strip().lower() or "unknown")
        object.__setattr__(self, "data_locations", cleaned)


@dataclass(frozen=True, slots=True)
class LocalityCheckResult:
    """Structured verdict for one GCS URI locality check."""

    allowed: bool
    host_region: str
    bucket: str
    bucket_location: str
    location_type: str
    uri: str
    operation: str
    reason: str


class CrossRegionTransferError(PermissionError):
    """Raised when a cross-region GCS transfer is blocked in ``ban`` mode."""

    def __init__(
        self,
        message: str = "",
        *,
        host_region: str = "",
        bucket: str = "",
        bucket_location: str = "",
        uri: str = "",
        operation: str = "",
        result: LocalityCheckResult | None = None,
    ) -> None:
        if result is not None:
            host_region, bucket = host_region or result.host_region, bucket or result.bucket
            bucket_location, uri = bucket_location or result.bucket_location, uri or result.uri
            operation = operation or result.operation
        operation = operation or "access"
        target = uri or (f"gs://{bucket}" if bucket else "<unknown>")
        msg = message or (
            f"{CROSS_REGION_TRANSFER_BANNED_REASON}: host in {host_region or 'unknown'} "
            f"attempted {operation} on {target} (bucket {bucket!r} location: {bucket_location or 'unknown'})"
        )
        super().__init__(msg)
        self.host_region = host_region
        self.bucket = bucket
        self.bucket_location = bucket_location
        self.uri = uri
        self.operation = operation
        self.result = result


@dataclass(frozen=True, slots=True)
class _GuardConfig:
    host_region: str
    mode: str
    allowed_buckets: frozenset[str]
    allow_multiregion: bool
    kill_on_violation: bool
    location_resolver: Callable[[str], BucketLocation | None] | None
    on_unknown: str
    on_violation: Callable[[LocalityCheckResult], None] | None
    terminate: Callable[[int], tp.NoReturn] | None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so bearer tokens are never forwarded to another host."""

    def redirect_request(self, req: tp.Any, fp: tp.Any, code: int, msg: str, headers: tp.Any, newurl: str) -> None:
        return None


_GUARD_LOCAL = threading.local()
_GUARD_LOCK = threading.RLock()
_CACHE_LOCK = threading.Lock()
_ACTIVE_GUARD: _GuardConfig | None = None
_MAX_LOCATION_CACHE_SIZE = 4096
_LOCATION_CACHE: dict[str, BucketLocation] = {}
_CACHED_TOKEN: str | None = None
_CACHED_TOKEN_EXPIRES_AT: float = 0.0


def _is_bypassed() -> bool:
    return getattr(_GUARD_LOCAL, "bypass_depth", 0) > 0


@contextmanager
def _bypass_region_guard() -> tp.Iterator[None]:
    depth = getattr(_GUARD_LOCAL, "bypass_depth", 0)
    _GUARD_LOCAL.bypass_depth = depth + 1
    try:
        yield
    finally:
        _GUARD_LOCAL.bypass_depth = depth


@contextmanager
def _mark_buckets_checked(buckets: Iterable[str]) -> tp.Iterator[None]:
    if (checked := getattr(_GUARD_LOCAL, "checked_buckets", None)) is None:
        _GUARD_LOCAL.checked_buckets = checked = set()
    added = [b for b in buckets if b not in checked]
    checked.update(added)
    try:
        yield
    finally:
        checked.difference_update(added)


def _header_get_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    return next((v for k, v in headers.items() if k.lower() == target), None)


def _is_google_metadata_response(headers: Mapping[str, str]) -> bool:
    return (flavor := _header_get_ci(headers, "Metadata-Flavor")) is not None and flavor.strip().lower() == "google"


def _valid_bearer_token(token: object) -> tp.TypeGuard[str]:
    return isinstance(token, str) and bool(token) and not any(ch in token for ch in ("\r", "\n", " ", "\t"))


def _read_bounded(stream: tp.Any, limit: int = _MAX_METADATA_RESPONSE_BYTES) -> bytes:
    output = bytearray()
    while chunk := stream.read(min(65536, limit - len(output) + 1)):
        output.extend(chunk)
        if len(output) > limit:
            raise ValueError("response exceeded size limit")
    return bytes(output)


def _decode_json_dict(raw: bytes) -> dict[str, tp.Any] | None:
    with suppress(UnicodeDecodeError, json.JSONDecodeError):
        if isinstance(decoded := json.loads(raw.decode("utf-8")), dict):
            return decoded
    return None


def _urllib_request(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None = None,
    *,
    timeout_s: float = _DEFAULT_LOOKUP_TIMEOUT_S,
    max_bytes: int = _MAX_METADATA_RESPONSE_BYTES,
    no_proxy: bool = False,
    swallow_http_read_error: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    handlers = (urllib.request.ProxyHandler({}), _NoRedirect()) if no_proxy else (_NoRedirect(),)
    try:
        with urllib.request.build_opener(*handlers).open(req, timeout=timeout_s) as resp:
            return resp.status, dict(resp.headers.items()), _read_bounded(resp, max_bytes)
    except urllib.error.HTTPError as error:
        with error:
            payload = b""
            try:
                payload = _read_bounded(error, max_bytes)
            except Exception:
                if not swallow_http_read_error:
                    raise
            return error.code, dict(error.headers.items()), payload


def _parse_metadata_token_payload(raw: bytes) -> tuple[str, float] | None:
    if (payload := _decode_json_dict(raw)) is None:
        return None
    try:
        token = payload.get("access_token")
        expires_in = float(payload.get("expires_in", 300))
    except (TypeError, ValueError):
        return None
    if not _valid_bearer_token(token) or not math.isfinite(expires_in) or expires_in <= 0:
        return None
    return token, max(1.0, expires_in - min(60.0, expires_in / 10.0))


def _normalize_region(region_or_zone: object) -> str:
    if not isinstance(region_or_zone, str):
        return ""
    cleaned = region_or_zone.strip().lower().rstrip("/").rsplit("/", 1)[-1]
    return m.group(1) if (m := _ZONE_RE.fullmatch(cleaned)) is not None else cleaned


def _infer_location_type(location: str, data_locations: tuple[str, ...] = ()) -> str:
    loc = location.strip().lower()
    if data_locations or loc in _PREDEFINED_DUAL_REGIONS:
        return "dual-region"
    return "multi-region" if loc in _MULTI_REGION_PREFIXES else ("region" if _REGION_RE.fullmatch(loc) else "unknown")


def _parse_bucket_location_fields(decoded: Mapping[str, object]) -> tuple[str, str, tuple[str, ...]] | None:
    if not isinstance(raw_location := decoded.get("location"), str) or not raw_location.strip():
        return None
    norm_location = raw_location.strip().lower()
    custom = decoded.get("customPlacementConfig") or decoded.get("custom_placement_config")
    raw_dl = (custom.get("dataLocations") or custom.get("data_locations")) if isinstance(custom, Mapping) else None
    data_locations = (
        tuple(item.strip().lower() for item in raw_dl if isinstance(item, str) and item.strip())
        if isinstance(raw_dl, (list, tuple))
        else ()
    )
    raw_lt = decoded.get("locationType") or decoded.get("location_type")
    loc_type = (
        raw_lt.strip().lower()
        if isinstance(raw_lt, str) and raw_lt.strip()
        else _infer_location_type(norm_location, data_locations)
    )
    return norm_location, loc_type, data_locations


def is_location_local_to_region(host_region: str, bucket_loc: BucketLocation, *, allow_multiregion: bool = True) -> bool:
    """Return whether ``bucket_loc`` is local to ``host_region`` under GCP locality rules."""
    if not (norm_host := _normalize_region(host_region)):
        return False
    loc = bucket_loc.location
    loc_type = bucket_loc.location_type
    if loc_type == "dual-region":
        return norm_host in (bucket_loc.data_locations or _PREDEFINED_DUAL_REGIONS.get(loc, ()))
    if loc_type == "multi-region" or loc in _MULTI_REGION_PREFIXES:
        prefixes = _MULTI_REGION_PREFIXES.get(loc) if allow_multiregion else None
        return prefixes is not None and norm_host.startswith(prefixes)
    return loc_type == "region" and bool(loc) and loc == norm_host


def _fetch_gce_metadata_token(*, timeout_s: float = _DEFAULT_METADATA_TIMEOUT_S) -> str | None:
    global _CACHED_TOKEN, _CACHED_TOKEN_EXPIRES_AT
    with _CACHE_LOCK:
        if _CACHED_TOKEN is not None and time.monotonic() < _CACHED_TOKEN_EXPIRES_AT:
            return _CACHED_TOKEN
    with _bypass_region_guard(), suppress(Exception):
        status, headers, raw = _urllib_request(
            "GET", _METADATA_TOKEN_URL, {"Metadata-Flavor": "Google"}, timeout_s=timeout_s, no_proxy=True
        )
        if status == 200 and _is_google_metadata_response(headers) and (parsed := _parse_metadata_token_payload(raw)):
            with _CACHE_LOCK:
                _CACHED_TOKEN = parsed[0]
                _CACHED_TOKEN_EXPIRES_AT = time.monotonic() + parsed[1]
            return parsed[0]
    return None


def clear_bucket_location_cache() -> None:
    """Clear process-level bucket location and metadata token caches."""
    global _CACHED_TOKEN, _CACHED_TOKEN_EXPIRES_AT
    with _CACHE_LOCK:
        _LOCATION_CACHE.clear()
        _CACHED_TOKEN = None
        _CACHED_TOKEN_EXPIRES_AT = 0.0


def prime_bucket_location_cache(bucket_location: BucketLocation) -> None:
    """Insert a resolved :class:`BucketLocation` into the process-level cache."""
    with _CACHE_LOCK:
        _LOCATION_CACHE.pop(bucket_location.bucket, None)
        _LOCATION_CACHE[bucket_location.bucket] = bucket_location
        while len(_LOCATION_CACHE) > _MAX_LOCATION_CACHE_SIZE:
            _LOCATION_CACHE.pop(next(iter(_LOCATION_CACHE)), None)


def resolve_bucket_location(
    bucket: str,
    *,
    transport: _Transport | None = None,
    token_provider: Callable[[], str | None] | None = None,
    timeout_s: float = _DEFAULT_LOOKUP_TIMEOUT_S,
    use_cache: bool = True,
) -> BucketLocation | None:
    """Resolve a GCS bucket's location metadata via the GCS JSON API."""
    if not isinstance(bucket, str) or not _BUCKET_NAME_RE.fullmatch(norm_bucket := bucket.strip().lower()):
        return None
    if use_cache:
        with _CACHE_LOCK:
            if (cached := _LOCATION_CACHE.get(norm_bucket)) is not None:
                return cached
    with _bypass_region_guard():
        token = None
        with suppress(Exception):
            token = (
                token_provider()
                if token_provider
                else _fetch_gce_metadata_token(timeout_s=min(timeout_s, _DEFAULT_METADATA_TIMEOUT_S))
            )
        headers = {"Authorization": f"Bearer {token}"} if _valid_bearer_token(token) else {}
        url = _GCS_BUCKET_API_TEMPLATE.format(bucket=urllib.parse.quote(norm_bucket, safe=""))
        with suppress(Exception):
            status, _, payload = (
                transport("GET", url, headers, None)
                if transport is not None
                else _urllib_request("GET", url, headers, timeout_s=timeout_s, swallow_http_read_error=True)
            )
            if status == 200 and (dec := _decode_json_dict(payload)) and (fields := _parse_bucket_location_fields(dec)):
                resolved = BucketLocation(norm_bucket, *fields)
                if use_cache:
                    prime_bucket_location_cache(resolved)
                return resolved
    return None


def extract_gcs_uris(text: str) -> tuple[str, ...]:
    """Extract all unique GCS URIs and GCS HTTP URLs from ``text`` in appearance order."""
    if not isinstance(text, str) or not text:
        return ()
    lower = text.lower()
    has_scheme = "gs://" in lower or "gcs://" in lower
    has_http = "googleapis.com" in lower or "storage.cloud.google.com" in lower
    if not (has_scheme or has_http):
        return ()
    pos = [(m.start(), m.group(0).rstrip(".:")) for m in _GCS_URI_RE.finditer(text)] if has_scheme else []
    if has_http:
        pos.extend(
            (m.start(), u)
            for m in _GCS_HTTP_URL_RE.finditer(text)
            if extract_bucket_from_gcs_http_url(u := m.group(0).rstrip(".:"))
        )
    return tuple(dict.fromkeys(uri for _, uri in sorted(pos, key=lambda item: item[0])))


def extract_bucket_from_gcs_uri(uri: str) -> str | None:
    """Return the validated lowercase bucket name from a ``gs://`` or ``gcs://`` URI, or ``None``."""
    if not isinstance(uri, str) or not (cleaned := uri.strip()):
        return None
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in {"gs", "gcs"} or parsed.username or parsed.password or ":" in parsed.netloc:
        return None
    bucket = parsed.netloc.strip().lower()
    return bucket if _BUCKET_NAME_RE.fullmatch(bucket) else None


def extract_bucket_from_gcs_http_url(url: str, host: str | None = None) -> str | None:
    """Extract a GCS bucket name from a GCS JSON/XML HTTP URL or request path."""
    if not isinstance(url, str) or not (cleaned := url.strip()):
        return None
    parsed = urllib.parse.urlsplit(cleaned)
    raw_host = parsed.hostname if parsed.scheme.lower() in {"http", "https"} else host
    if not isinstance(raw_host, str) or not (h := raw_host.strip().lower()):
        return None
    eff = (h[1:e] if (e := h.find("]")) != -1 else h) if h.startswith("[") else h.split(":", 1)[0].rstrip(".")
    if not eff:
        return None
    path = parsed.path or ""
    query = parsed.query or ""
    if eff not in _GCS_API_HOSTS and eff.endswith(".storage.googleapis.com"):
        return sub if _BUCKET_NAME_RE.fullmatch(sub := eff[: -len(".storage.googleapis.com")]) else None
    is_reg = bool(_GCS_REGIONAL_HOST_RE.fullmatch(eff))
    if eff not in _GCS_API_HOSTS and not is_reg:
        return None
    if _is_bypassed() and query and _GCS_META_PATH_RE.fullmatch(path):
        fields = urllib.parse.parse_qs(query, keep_blank_values=False).get("fields") or ()
        tokens = {p.strip().lower() for val in fields for p in val.split(",") if p.strip()}
        if tokens and tokens <= {"location", "locationtype", "customplacementconfig"}:
            return None
    if m := _GCS_JSON_API_BUCKET_RE.match(path):
        cand = urllib.parse.unquote(m.group(1)).strip().lower()
        return cand if _BUCKET_NAME_RE.fullmatch(cand) else None
    if (eff in _GCS_PATH_HOSTS or is_reg) and (segs := [s for s in path.split("/") if s]):
        first = urllib.parse.unquote(segs[0]).strip().lower()
        if first not in _GCS_RESERVED_FIRST_SEGMENTS and _BUCKET_NAME_RE.fullmatch(first):
            return first
    return None


def check_gcs_uri_locality(
    uri: str,
    *,
    host_region: str,
    operation: str = "access",
    allowed_buckets: Iterable[str] = (),
    allow_multiregion: bool = True,
    location_resolver: Callable[[str], BucketLocation | None] | None = None,
    on_unknown: str = "allow",
    bucket_location: BucketLocation | None = None,
) -> LocalityCheckResult:
    """Evaluate whether accessing ``uri`` from ``host_region`` is local or cross-region."""
    norm_host = _normalize_region(host_region)

    def _verdict(ok: bool, reason: str, bkt: str = "", loc: str = "unknown", lt: str = "unknown") -> LocalityCheckResult:
        return LocalityCheckResult(ok, norm_host, bkt, loc, lt, uri, operation, reason)

    if (bucket := extract_bucket_from_gcs_uri(uri) or extract_bucket_from_gcs_http_url(uri)) is None:
        return _verdict(True, "not a GCS URI", loc="")
    if bucket in {item.strip().lower() for item in allowed_buckets if isinstance(item, str) and item.strip()}:
        return _verdict(True, f"bucket {bucket!r} is explicitly allowlisted", bucket, "allowlisted", "allowlisted")
    norm_on_unknown = on_unknown.strip().lower()
    allow_unresolved = norm_on_unknown not in _DENY_ON_UNKNOWN
    if not norm_host:
        return _verdict(allow_unresolved, "host region is unknown", bucket)
    if (resolved := bucket_location) is None:
        with _bypass_region_guard():
            resolved = (location_resolver or resolve_bucket_location)(bucket)
    if resolved is None:
        msg = f"bucket {bucket!r} location could not be resolved (on_unknown={norm_on_unknown})"
        return _verdict(allow_unresolved, msg, bucket)
    local = is_location_local_to_region(norm_host, resolved, allow_multiregion=allow_multiregion)
    if local:
        reason = f"bucket {bucket!r} ({resolved.location_type}:{resolved.location}) is local to {norm_host}"
    else:
        reason = (
            f"host in {norm_host} attempted {operation} on {uri} "
            f"(bucket {bucket!r} location: {resolved.location}, type: {resolved.location_type})"
        )
    return _verdict(local, reason, bucket, resolved.location, resolved.location_type)


def _enforce_uri_with_config(
    uri: str, *, operation: str, config: _GuardConfig, bucket_location: BucketLocation | None = None
) -> LocalityCheckResult:
    c = config
    result = check_gcs_uri_locality(
        uri,
        host_region=c.host_region,
        operation=operation,
        allowed_buckets=c.allowed_buckets,
        allow_multiregion=c.allow_multiregion,
        location_resolver=c.location_resolver,
        on_unknown=c.on_unknown,
        bucket_location=bucket_location,
    )
    if result.allowed:
        return result
    prefix = "eyvan-cross-region-transfer-warning" if c.mode == "warn" else CROSS_REGION_TRANSFER_BANNED_MARKER
    attrs = ("host_region", "bucket", "bucket_location", "operation", "uri")
    vals = "".join(f" {k}={getattr(result, k).replace(chr(13), ' ').replace(chr(10), ' ').strip()}" for k in attrs)
    with suppress(Exception):
        if sys.stderr is not None:
            sys.stderr.write(f"{prefix}{vals}\n")
            sys.stderr.flush()
    if c.on_violation is not None:
        c.on_violation(result)
    if c.mode == "warn":
        return result
    if c.kill_on_violation:
        (c.terminate or terminate_on_violation)(CROSS_REGION_TRANSFER_BANNED_EXIT_CODE)
    raise CrossRegionTransferError(result=result)


def is_cross_region_guard_active() -> bool:
    """Return whether a cross-region GCS transfer guard is currently armed."""
    return _ACTIVE_GUARD is not None


def enforce_gcs_access(
    uri: str, *, operation: str = "access", bucket_location: BucketLocation | None = None
) -> LocalityCheckResult | None:
    """Enforce the currently active cross-region guard on ``uri``, if armed."""
    if (config := _ACTIVE_GUARD) is None or _is_bypassed():
        return None
    return _enforce_uri_with_config(uri, operation=operation, config=config, bucket_location=bucket_location)


def _extract_gcs_targets_from_spec(spec: tp.Any, *, _depth: int = 0, _seen: set[int] | None = None) -> list[str]:
    if _depth > 32 or spec is None:
        return []
    seen = set() if _seen is None else _seen
    if isinstance(spec, str):
        found = list(extract_gcs_uris(spec))
        if (stripped := spec.lstrip()).startswith(("{", "[")):
            with suppress(json.JSONDecodeError):
                found.extend(_extract_gcs_targets_from_spec(json.loads(stripped), _depth=_depth + 1, _seen=seen))
        return list(dict.fromkeys(found))
    if (obj_id := id(spec)) in seen:
        return []
    seen.add(obj_id)
    uris: list[str] = []
    children: tuple[tp.Any, ...] = ()
    if isinstance(spec, Mapping):
        drv = spec.get("driver")
        bkt = spec.get("bucket")
        if isinstance(drv, str) and drv.strip().lower() in {"gcs", "gcs_grpc"} and isinstance(bkt, str):
            if _BUCKET_NAME_RE.fullmatch(nb := bkt.strip().lower()):
                rel = spec["path"].lstrip("/") if isinstance(spec.get("path"), str) else ""
                uris.append(f"gs://{nb}/{rel}" if rel else f"gs://{nb}")
        children = tuple(spec.values())
    elif isinstance(spec, (list, tuple)):
        children = tuple(spec)
    elif callable(to_json := getattr(spec, "to_json", None)):
        with suppress(Exception):
            children = (to_json(),)
    for child in children:
        uris.extend(_extract_gcs_targets_from_spec(child, _depth=_depth + 1, _seen=seen))
    return list(dict.fromkeys(uris))


def _path_to_gcs_uri(raw: tp.Any, *, is_api_call: bool = False) -> str | None:
    if not isinstance(raw, str) or not (cleaned := raw.strip()):
        return None
    lowered = cleaned.lower()
    if lowered.startswith("gcs://"):
        cleaned, lowered = "gs://" + cleaned[6:], "gs://" + lowered[6:]
    if lowered.startswith("gs://"):
        return cleaned if extract_bucket_from_gcs_uri(cleaned) is not None else None
    if lowered.startswith(("http://", "https://")):
        return cleaned if extract_bucket_from_gcs_http_url(cleaned) is not None else None
    trimmed = cleaned.lstrip("/")
    if is_api_call:
        if trimmed.startswith("b/") and _BUCKET_NAME_RE.fullmatch(
            b_seg := urllib.parse.unquote(trimmed[2:].split("/", 1)[0]).strip().lower()
        ):
            return f"gs://{b_seg}"
        api_bkt = extract_bucket_from_gcs_http_url("/" + trimmed, host="storage.googleapis.com")
        return f"gs://{api_bkt}" if api_bkt is not None else None
    bucket = trimmed.split("/", 1)[0].strip().lower()
    return f"gs://{trimmed}" if _BUCKET_NAME_RE.fullmatch(bucket) else None


def _decode_subprocess_token(item: tp.Any) -> str | None:
    if not isinstance(item, (str, bytes, bytearray, os.PathLike)):
        return None
    try:
        return os.fsdecode(bytes(item) if isinstance(item, bytearray) else item)
    except Exception:
        return bytes(item).decode("utf-8", errors="replace") if isinstance(item, (bytes, bytearray)) else None


def _extract_shell_gcs_uris(script: str, *, force_rclone: bool = False) -> tuple[str, ...]:
    lower = script.lower()
    if not force_rclone and not (
        ("gcloud" in lower and "storage" in lower) or any(t in lower for t in ("gsutil", "curl", "wget", "rclone"))
    ):
        return ()
    if force_rclone or "rclone" in lower:
        rclone = (f"gs://{m.group(1).lower()}" for m in _RCLONE_GCS_REMOTE_RE.finditer(script))
        return tuple(dict.fromkeys((*extract_gcs_uris(script), *rclone)))
    return extract_gcs_uris(script)


def _extract_subprocess_gcs_uris(args: tp.Any, executable: tp.Any = None) -> tuple[str, tuple[str, ...]]:
    if isinstance(args, (str, bytes, bytearray)):
        uris = _extract_shell_gcs_uris(script) if (script := _decode_subprocess_token(args)) else ()
        return ("subprocess.shell", uris) if uris else ("", ())
    if isinstance(args, os.PathLike) or not isinstance(args, (list, tuple)) or not args:
        return "", ()
    if not (tokens := [d for item in args if (d := _decode_subprocess_token(item)) is not None]):
        return "", ()
    exec_tok = _decode_subprocess_token(executable)
    rem = [exec_tok, *tokens[1:]] if exec_tok is not None else list(tokens)
    for _ in range(8):
        if not rem or (val_flags := _WRAPPER_FLAGS.get(wprog := os.path.basename(rem[0]).lower())) is None:
            break
        idx = 1
        while idx < len(rem):
            if (tok := rem[idx]) == "--":
                idx += 1
                break
            if tok in val_flags or tok.startswith("-") or (wprog == "env" and "=" in tok and not tok.startswith("=")):
                idx += 2 if tok in val_flags else 1
            else:
                idx += int(wprog == "timeout")
                break
        if idx >= len(rem):
            break
        rem = rem[idx:]
    if not rem:
        return "", ()
    prog = os.path.basename(rem[0]).lower()
    tail = " ".join(rem[1:])
    if prog in {"gsutil", "gsutil.py"}:
        return "subprocess.gsutil", extract_gcs_uris(tail)
    if prog in {"gcloud", "gcloud.py"}:
        return (
            ("subprocess.gcloud", extract_gcs_uris(tail)) if any(t.lower() == "storage" for t in rem[1:]) else ("", ())
        )
    if prog in {"curl", "wget", "rclone"}:
        uris = _extract_shell_gcs_uris(tail, force_rclone=True) if prog == "rclone" else extract_gcs_uris(tail)
        return (f"subprocess.{prog}", uris) if uris else ("", ())
    if prog in _SHELL_EXECUTABLES:
        for idx, tok in enumerate(rem[1:], start=1):
            if tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]:
                return (
                    (f"subprocess.{prog}", uris)
                    if idx + 1 < len(rem) and (uris := _extract_shell_gcs_uris(rem[idx + 1]))
                    else ("", ())
                )
    return "", ()


def _wrap_guarded(original: tp.Any, pre_check: Callable[..., Iterable[str] | None]) -> tp.Any:
    if inspect.iscoroutinefunction(original):

        async def _async_wrapper(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
            if (cfg := _ACTIVE_GUARD) is None or _is_bypassed() or not (checked := pre_check(cfg, *args, **kwargs)):
                return await original(*args, **kwargs)
            with _mark_buckets_checked(checked):
                return await original(*args, **kwargs)

        return _async_wrapper

    def _sync_wrapper(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        if (cfg := _ACTIVE_GUARD) is None or _is_bypassed() or not (checked := pre_check(cfg, *args, **kwargs)):
            return original(*args, **kwargs)
        with _mark_buckets_checked(checked):
            return original(*args, **kwargs)

    return _sync_wrapper


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, wrapped: importlib.abc.Loader, fullname: str) -> None:
        self._wrapped = wrapped
        self._fullname = fullname

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> tp.Any:
        return create(spec) if callable(create := getattr(self._wrapped, "create_module", None)) else None

    def exec_module(self, module: tp.Any) -> None:
        if callable(exec_fn := getattr(self._wrapped, "exec_module", None)):
            exec_fn(module)
        elif callable(load_fn := getattr(self._wrapped, "load_module", None)):
            module = load_fn(self._fullname)
        with _GUARD_LOCK:
            if _ACTIVE_GUARD is not None:
                _HOOKS.patch_watched(self._fullname, module)


class _LazyModulePatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._local = threading.local()

    def find_spec(
        self, fullname: str, path: tp.Sequence[str] | None, target: tp.Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in _WATCHED_MODULES or _ACTIVE_GUARD is None or getattr(self._local, "reentering", False):
            return None
        self._local.reentering = True
        try:
            for f in list(sys.meta_path):
                if (
                    f is not self
                    and callable(fn := getattr(f, "find_spec", None))
                    and (spec := fn(fullname, path, target))
                    and spec.loader
                ):
                    spec.loader = _PatchingLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._local.reentering = False


class _HookManager:
    """Manages idempotent monkeypatching and clean restoration of runtime transfer hooks."""

    def __init__(self) -> None:
        self._patched_attrs: list[tuple[tp.Any, str, bool, tp.Any]] = []
        self._patched_targets: set[tuple[int, str]] = set()
        self._finder: importlib.abc.MetaPathFinder | None = None

    def _patch_once(self, target: tp.Any, attr: str, build: Callable[[tp.Any], tp.Any]) -> None:
        if (key := (id(target), attr)) in self._patched_targets:
            return
        target_dict = getattr(target, "__dict__", {})
        had_own = attr in target_dict
        original = target_dict.get(attr) if had_own else None
        setattr(target, attr, build(original if had_own else inspect.getattr_static(target, attr)))
        self._patched_attrs.append((target, attr, had_own, original))
        self._patched_targets.add(key)

    def _guard(self, target: tp.Any, attr: str, check: Callable[..., tp.Any]) -> None:
        self._patch_once(target, attr, lambda orig: _wrap_guarded(orig, check))

    @staticmethod
    def _enforce_if_unchecked(uri: str, bucket: str | None, operation: str, config: _GuardConfig) -> str | None:
        if bucket is None or bucket in (getattr(_GUARD_LOCAL, "checked_buckets", None) or ()):
            return None
        _enforce_uri_with_config(uri, operation=operation, config=config)
        return bucket

    @classmethod
    def _check_urllib(
        cls, cfg: _GuardConfig, _s: tp.Any, fullurl: tp.Any, *a: tp.Any, **kw: tp.Any
    ) -> tuple[str, ...] | None:
        if isinstance(fullurl, urllib.request.Request):
            url = fullurl.full_url
            method = fullurl.get_method().lower()
        else:
            url = str(fullurl)
            method = "post" if (a[0] if a else kw.get("data")) is not None else "get"
        b = cls._enforce_if_unchecked(url, extract_bucket_from_gcs_http_url(url), f"urllib.{method}", cfg)
        return (b,) if b is not None else None

    @classmethod
    def _check_http(
        cls, mark: bool, cfg: _GuardConfig, conn: tp.Any, method: str, url: str, *a: tp.Any, **kw: tp.Any
    ) -> tuple[str, ...] | None:
        headers = (kw["headers"] if "headers" in kw else (a[1] if len(a) >= 2 else None)) if mark else None
        host = getattr(conn, "host", None)
        bucket = extract_bucket_from_gcs_http_url(url, host=host)
        if bucket is None and isinstance(headers, Mapping) and (h_host := _header_get_ci(headers, "Host")):
            if (bucket := extract_bucket_from_gcs_http_url(url, host=h_host)) is not None:
                host = h_host
        full_uri = (
            url
            if url.startswith(("http://", "https://"))
            else f"{'https' if isinstance(conn, http.client.HTTPSConnection) else 'http'}://{host}{url}"
        )
        b = cls._enforce_if_unchecked(full_uri, bucket, f"http.{str(method).lower()}", cfg)
        return (b,) if (mark and b is not None) else None

    @staticmethod
    def _check_popen(cfg: _GuardConfig, _self: tp.Any, args: tp.Any, *_a: tp.Any, **kw: tp.Any) -> None:
        op, uris = _extract_subprocess_gcs_uris(args, executable=kw.get("executable"))
        for uri in uris:
            _enforce_uri_with_config(uri, operation=op, config=cfg)

    @staticmethod
    def _check_ts(cfg: _GuardConfig, args: tuple[tp.Any, ...], kw: Mapping[str, tp.Any], is_cm: bool, op: str) -> None:
        idx = int(is_cm)
        for uri in _extract_gcs_targets_from_spec(args[idx] if len(args) > idx else kw.get("spec")):
            _enforce_uri_with_config(uri, operation=op, config=cfg)

    @classmethod
    def _check_gcsfs(
        cls, cfg: _GuardConfig, method: str, args: tuple[tp.Any, ...], kw: Mapping[str, tp.Any]
    ) -> list[str]:
        is_api = method == "_call"
        raw = (
            (args[1] if len(args) >= 2 else kw.get("path" if is_api else "rpath"))
            if method in {"_call", "put"}
            else (args[0] if args else kw.get("rpath" if method == "get" else "path"))
        )
        items = (raw,) if isinstance(raw, str) else raw if isinstance(raw, (Mapping, list, tuple)) else ()
        checked: list[str] = []
        for uri in dict.fromkeys(u for item in items if (u := _path_to_gcs_uri(item, is_api_call=is_api)) is not None):
            bucket = extract_bucket_from_gcs_uri(uri) or extract_bucket_from_gcs_http_url(uri)
            if (b := cls._enforce_if_unchecked(uri, bucket, f"gcsfs.{method}", cfg)) is not None:
                checked.append(b)
        return checked

    def patch_watched(self, fullname: str, module: tp.Any) -> None:
        if fullname == "tensorstore":
            if callable(getattr(module, "open", None)):
                self._guard(module, "open", lambda c, *a, **kw: self._check_ts(c, a, kw, False, "tensorstore.open"))
            if (kvstore := getattr(module, "KvStore", None)) is not None and hasattr(kvstore, "open"):

                def _wrap_kv(raw: tp.Any) -> tp.Any:
                    is_cm = isinstance(raw, classmethod)
                    fn = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
                    w = _wrap_guarded(
                        fn, lambda c, *a, **kw: self._check_ts(c, a, kw, is_cm, "tensorstore.KvStore.open")
                    )
                    return classmethod(w) if is_cm else staticmethod(w)

                self._patch_once(kvstore, "open", _wrap_kv)
        elif fullname == "gcsfs" and (fs_cls := getattr(module, "GCSFileSystem", None)) is not None:
            for name in _GCSFS_HOOKED_METHODS:
                if callable(getattr(fs_cls, name, None)):
                    self._guard(fs_cls, name, lambda c, _s, *a, m=name, **kw: self._check_gcsfs(c, m, a, kw))

    def install(self) -> None:
        for target, attr, check in (
            (urllib.request.OpenerDirector, "open", self._check_urllib),
            (http.client.HTTPConnection, "request", lambda *a, **kw: self._check_http(True, *a, **kw)),
            (http.client.HTTPConnection, "putrequest", lambda *a, **kw: self._check_http(False, *a, **kw)),
            (subprocess.Popen, "__init__", self._check_popen),
        ):
            self._guard(target, attr, check)
        for mod_name in _WATCHED_MODULES:
            if (loaded := sys.modules.get(mod_name)) is not None:
                self.patch_watched(mod_name, loaded)
        if self._finder is None:
            self._finder = _LazyModulePatchFinder()
            sys.meta_path.insert(0, self._finder)

    def uninstall(self) -> None:
        for target, attr, had_own, original in reversed(self._patched_attrs):
            with suppress(AttributeError):
                if had_own:
                    setattr(target, attr, original)
                else:
                    delattr(target, attr)
        self._patched_attrs.clear()
        self._patched_targets.clear()
        if self._finder is not None:
            with suppress(ValueError):
                sys.meta_path.remove(self._finder)
            self._finder = None


_HOOKS = _HookManager()


def enable_cross_region_guard(
    *,
    host_region: str,
    mode: str = "ban",
    allowed_buckets: Iterable[str] = (),
    allow_multiregion: bool = True,
    kill_on_violation: bool = False,
    location_resolver: Callable[[str], BucketLocation | None] | None = None,
    on_unknown: str = "allow",
    on_violation: Callable[[LocalityCheckResult], None] | None = None,
    terminate: Callable[[int], tp.NoReturn] | None = None,
) -> bool:
    """Install live runtime hooks enforcing cross-region GCS transfer locality."""
    global _ACTIVE_GUARD
    norm_mode = mode.strip().lower() if isinstance(mode, str) else ""
    if norm_mode not in _VALID_POLICIES:
        raise ValueError(f"unsupported cross-region transfer policy {mode!r}; expected 'allow', 'warn', or 'ban'")
    norm_host = _normalize_region(host_region)
    with _GUARD_LOCK:
        if norm_mode == "allow" or not norm_host:
            disable_cross_region_guard()
            return False
        allowed = frozenset(i.strip().lower() for i in allowed_buckets if isinstance(i, str) and i.strip())
        multi = bool(allow_multiregion)
        kill = bool(kill_on_violation)
        unk = on_unknown.strip().lower() if isinstance(on_unknown, str) else "allow"
        _ACTIVE_GUARD = _GuardConfig(
            norm_host, norm_mode, allowed, multi, kill, location_resolver, unk, on_violation, terminate
        )
        _HOOKS.install()
        return True


def disable_cross_region_guard() -> None:
    """Disarm the cross-region GCS transfer guard and restore every patched hook."""
    global _ACTIVE_GUARD
    with _GUARD_LOCK:
        _ACTIVE_GUARD = None
        _HOOKS.uninstall()


@contextmanager
def cross_region_guard(**kwargs: tp.Any) -> tp.Iterator[bool]:
    """Temporarily arm the cross-region GCS transfer guard within a ``with`` block."""
    global _ACTIVE_GUARD
    with _GUARD_LOCK:
        previous = _ACTIVE_GUARD
    armed = enable_cross_region_guard(**kwargs)
    try:
        yield armed
    finally:
        with _GUARD_LOCK:
            _ACTIVE_GUARD = previous
            if previous is None:
                _HOOKS.uninstall()
            else:
                _HOOKS.install()


def arm_cross_region_guard_from_environment(environment: Mapping[str, str] | None = None, **kwargs: tp.Any) -> bool:
    """Arm the cross-region GCS transfer guard from Eyvan's runtime environment variables."""
    env = os.environ if environment is None else environment
    raw_policy = (env.get(CROSS_REGION_POLICY_ENV) or "").strip().lower()
    if not raw_policy or raw_policy == "allow":
        return False
    if raw_policy not in _VALID_POLICIES:
        raise ValueError(
            f"{CROSS_REGION_POLICY_ENV} must be 'allow', 'warn', or 'ban', got {env.get(CROSS_REGION_POLICY_ENV)!r}"
        )
    if not (host_region := (env.get(HOST_REGION_ENV) or "").strip()):
        return False
    allowed = tuple(i.strip() for i in env.get(CROSS_REGION_ALLOWED_BUCKETS_ENV, "").split(",") if i.strip())
    multi = (env.get(CROSS_REGION_ALLOW_MULTIREGION_ENV) or "1").strip().lower() not in {"0", "false", "no", "off"}
    kill = (env.get(CROSS_REGION_KILL_ENV) or "0").strip().lower() in {"1", "true", "yes", "on"}
    base: dict[str, tp.Any] = {"host_region": host_region, "mode": raw_policy, "allowed_buckets": allowed}
    return enable_cross_region_guard(**base, allow_multiregion=multi, kill_on_violation=kill, **kwargs)
