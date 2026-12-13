# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""GCP/TPU environment detection and stdlib GCS JSON API bucket backend."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import typing as tp
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import quote, urlencode

from eyvan._internal.subprocess_env import provider_cli_env
from eyvan.storage import _config, _naming
from eyvan.storage import _region_guard as _rg
from eyvan.storage._config import (
    BucketNameConflictError,
    StorageAuthError,
    StorageBackendError,
    StorageConfigError,
    StorageConfigStore,
)

Transport = tp.Callable[[str, str, dict[str, str], bytes | None], tuple[int, tp.Mapping[str, str], bytes]]
TokenProvider = tp.Callable[[], str]
MetadataFetcher = tp.Callable[[str, float], tuple[int, tp.Mapping[str, str], bytes] | None]
GcloudRunner = tp.Callable[[tuple[str, ...], float], tuple[int, str]]

_METADATA_IP_ROOT = "http://169.254.169.254/computeMetadata/v1"
_METADATA_HOST_ROOT = "http://metadata.google.internal/computeMetadata/v1"
_GCS_API_ROOT = "https://storage.googleapis.com/storage/v1"
_DEFAULT_METADATA_PROBE_TIMEOUT_S = 0.2
_DEFAULT_METADATA_READ_TIMEOUT_S = 1.5
_DEFAULT_GCLOUD_TIMEOUT_S = 2.0
_DEFAULT_GCLOUD_TOKEN_TIMEOUT_S = 15.0
_DEFAULT_GCLOUD_STORAGE_TIMEOUT_S = 30.0
_DEFAULT_API_TIMEOUT_S = 30.0
_MAX_API_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_LOCAL_FILE_BYTES = 256 * 1024
_MAX_LIST_PAGES = 20
_GCLOUD_TOKEN_TTL_S = 300.0
_VALID_STORAGE_CLASSES = frozenset("STANDARD NEARLINE COLDLINE ARCHIVE".split())
_YAML_PROJECT_RE = re.compile(r"^\s*project\s*:\s*(?P<val>[^#\r\n]+?)\s*(?:#.*)?$")
_GCS_LABEL_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_GCS_LABEL_VAL_RE = re.compile(r"^[a-z0-9_-]{0,63}$")
_GSUTIL_LABEL_RE = re.compile(r'^"([^"]+)"\s*:\s*"([^"]*)"')
_GSUTIL_SCALAR_KEYS = {
    "Location constraint": "location",
    "Location type": "location_type",
    "Storage class": "storage_class",
}

_CONTEXT_CACHE_LOCK = threading.Lock()
_CONTEXT_CACHE: dict[tuple[str, str, bool, int | None, int | None, int | None], GcpContext] = {}
_METADATA_PROBE_DONE = False
_METADATA_PROBE_VALUE: GcpContext | None = None


@dataclass(frozen=True, slots=True)
class GcpContext:
    """Detected GCP/TPU runtime environment context."""

    on_gcp: bool
    project: str | None = None
    zone: str | None = None
    region: str | None = None
    accelerator_type: str | None = None
    source: str = "none"


@dataclass(frozen=True, slots=True)
class BucketInfo:
    """Metadata describing one GCS bucket returned by a :class:`StorageBackend`."""

    name: str
    location: str
    project_number: str | None = None
    storage_class: str = "STANDARD"
    uniform_access: bool = True
    created: bool = False
    location_type: str = "region"
    data_locations: tuple[str, ...] = ()
    labels: tuple[tuple[str, str], ...] = ()

    def label_map(self) -> dict[str, str]:
        return dict(self.labels)


@tp.runtime_checkable
class StorageBackend(tp.Protocol):
    """Pluggable bucket control backend used by ``eyvan.storage``."""

    def bucket_exists(self, bucket: str) -> bool: ...
    def get_bucket(self, bucket: str) -> BucketInfo | None: ...
    def create_bucket(
        self, bucket: str, *, project: str, location: str, storage_class: str = "STANDARD", uniform_access: bool = True
    ) -> BucketInfo: ...


def _default_metadata_fetcher(url: str, timeout_s: float) -> tuple[int, tp.Mapping[str, str], bytes] | None:
    with suppress(Exception):
        return _rg._urllib_request(
            "GET", url, {"Metadata-Flavor": "Google"}, timeout_s=timeout_s, max_bytes=65536, no_proxy=True
        )
    return None


def _run_cli(binary: str, args: tuple[str, ...], timeout_s: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            (binary, *args), check=False, capture_output=True, text=True, timeout=timeout_s, env=provider_cli_env()
        )
    except (OSError, subprocess.SubprocessError):
        return -1, ""
    return proc.returncode, proc.stdout.strip()


_default_gcloud_runner: GcloudRunner = partial(_run_cli, "gcloud")
_default_gsutil_runner: GcloudRunner = partial(_run_cli, "gsutil")


def gcs_cli_available() -> bool:
    """Return whether ``gcloud`` or ``gsutil`` is available on ``PATH``."""
    return bool(shutil.which("gcloud") or shutil.which("gsutil"))


def _safe_validate(value: object, validator: tp.Callable[[str], str]) -> str | None:
    if isinstance(value, str) and (stripped := value.strip()) and stripped.lower() != "(unset)":
        with suppress(ValueError):
            return validator(stripped)
    return None


def _probe_gce_metadata(
    *,
    metadata_fetcher: MetadataFetcher | None = None,
    probe_timeout_s: float = _DEFAULT_METADATA_PROBE_TIMEOUT_S,
    read_timeout_s: float = _DEFAULT_METADATA_READ_TIMEOUT_S,
) -> GcpContext | None:
    fetcher = metadata_fetcher or _default_metadata_fetcher

    def _get(url: str, timeout_s: float) -> str | None:
        resp = fetcher(url, timeout_s)
        if resp is not None and resp[0] == 200 and _rg._is_google_metadata_response(resp[1]):
            return resp[2].decode("utf-8", errors="replace").strip()
        return None

    base_root = project_raw = None
    for idx, root in enumerate((_METADATA_IP_ROOT, _METADATA_HOST_ROOT)):
        started = time.monotonic()
        if (project_raw := _get(f"{root}/project/project-id", probe_timeout_s)) is not None:
            base_root = root
            break
        if idx == 0 and (time.monotonic() - started) >= probe_timeout_s * 0.6:
            return None
    if base_root is None:
        return None

    raw_zone = _get(f"{base_root}/instance/zone", read_timeout_s)
    zone = _safe_validate(raw_zone.rstrip("/").rsplit("/", 1)[-1], _naming.validate_zone) if raw_zone else None
    region = _naming.zone_to_region(zone) if zone is not None else None
    accel = _get(f"{base_root}/instance/attributes/accelerator-type", read_timeout_s)
    accelerator_type = accel if accel and len(accel) <= 64 else None
    if accelerator_type is None and (tpu_env := _get(f"{base_root}/instance/attributes/tpu-env", read_timeout_s)):
        for line in tpu_env.splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip().upper() == "ACCELERATOR_TYPE" and 0 < len(v := value.strip().strip("'\"")) <= 64:
                accelerator_type = v
                break
    proj = _safe_validate(project_raw, _naming.validate_project_id)
    return GcpContext(True, proj, zone, region, accelerator_type, "gce-metadata")


def _read_local_json_dict(path: Path) -> dict[str, tp.Any] | None:
    with suppress(StorageConfigError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw = _config._read_regular_file_bounded(path, _MAX_LOCAL_FILE_BYTES)
        if raw is not None and isinstance(decoded := json.loads(raw.decode("utf-8")), dict):
            return decoded
    return None


def _read_local_gcs_uri(path: Path, field_name: str) -> tuple[str, str] | None:
    doc = _read_local_json_dict(path)
    uri = doc.get(field_name) if doc is not None else None
    if isinstance(uri, str) and uri.strip().lower().startswith("gs://"):
        with suppress(ValueError):
            return _naming.parse_gcs_uri(uri.strip())
    return None


def _read_native_runtime_project(home: Path) -> str | None:
    doc = _read_local_json_dict(home / ".eyvan" / "gcp-native-runtime.json")
    return _safe_validate(doc.get("project_id"), _naming.validate_project_id) if doc is not None else None


def read_local_preferred_buckets(home: Path | None = None) -> tuple[str, ...]:
    """Return GCS bucket names already referenced by local Eyvan runtime/tracker profiles."""
    eyvan = (Path.home() if home is None else home) / ".eyvan"
    srcs = ((eyvan / "gcp-native-runtime.json", "artifact_root_uri"), (eyvan / "tracker" / "record.json", "store"))
    return tuple(dict.fromkeys(p[0] for path, field in srcs if (p := _read_local_gcs_uri(path, field)) is not None))


def read_local_tracker_store_uri(home: Path | None = None) -> str | None:
    """Return the ``gs://...`` store URI from ``~/.eyvan/tracker/record.json`` if present."""
    parsed = _read_local_gcs_uri((Path.home() if home is None else home) / ".eyvan" / "tracker" / "record.json", "store")
    return None if parsed is None else (f"gs://{parsed[0]}/{parsed[1]}" if parsed[1] else f"gs://{parsed[0]}")


def _read_autoscale_defaults_project(home: Path) -> str | None:
    with suppress(StorageConfigError, OSError, UnicodeDecodeError):
        raw = _config._read_regular_file_bounded(home / ".eyvan" / "autoscale" / "defaults.yaml", _MAX_LOCAL_FILE_BYTES)
        for line in (raw.decode("utf-8") if raw is not None else "").splitlines():
            if (match := _YAML_PROJECT_RE.match(line)) is not None:
                cand = match.group("val").strip().strip("'\"")
                return (
                    None
                    if cand.lower() in {"", "null", "~", "none"}
                    else _safe_validate(cand, _naming.validate_project_id)
                )
    return None


def clear_gcp_context_cache() -> None:
    """Clear the process-level caches used by :func:`detect_gcp_context`."""
    global _METADATA_PROBE_DONE, _METADATA_PROBE_VALUE
    with _CONTEXT_CACHE_LOCK:
        _CONTEXT_CACHE.clear()
        _METADATA_PROBE_DONE = False
        _METADATA_PROBE_VALUE = None


def _path_mtime_ns(path: Path) -> int | None:
    with suppress(OSError):
        return path.lstat().st_mtime_ns
    return None


def detect_gcp_context(
    *,
    refresh: bool = False,
    config_path: Path | str | None = None,
    allow_gcloud: bool = True,
    metadata_timeout_s: float = _DEFAULT_METADATA_PROBE_TIMEOUT_S,
    gcloud_timeout_s: float = _DEFAULT_GCLOUD_TIMEOUT_S,
    metadata_fetcher: MetadataFetcher | None = None,
    gcloud_runner: GcloudRunner | None = None,
) -> GcpContext:
    """Detect the active GCP/TPU context via GCE metadata, local configs, or read-only gcloud."""
    global _METADATA_PROBE_DONE, _METADATA_PROBE_VALUE
    home = Path.home()
    storage_store = StorageConfigStore(config_path)
    storage_path = storage_store.path
    eyvan_dir = home / ".eyvan"
    meta_cacheable = metadata_fetcher is None and metadata_timeout_s == _DEFAULT_METADATA_PROBE_TIMEOUT_S
    use_cache = meta_cacheable and gcloud_runner is None and gcloud_timeout_s == _DEFAULT_GCLOUD_TIMEOUT_S
    mtimes = tuple(
        _path_mtime_ns(p)
        for p in (storage_path, eyvan_dir / "gcp-native-runtime.json", eyvan_dir / "autoscale" / "defaults.yaml")
    )
    cache_key = (str(home), str(storage_path), bool(allow_gcloud), mtimes[0], mtimes[1], mtimes[2])
    detected: GcpContext | None = None
    have_meta = False
    if not refresh and (use_cache or meta_cacheable):
        with _CONTEXT_CACHE_LOCK:
            if use_cache and (cached := _CONTEXT_CACHE.get(cache_key)) is not None:
                return cached
            if meta_cacheable and _METADATA_PROBE_DONE:
                detected = _METADATA_PROBE_VALUE
                have_meta = True
    if not have_meta:
        detected = _probe_gce_metadata(metadata_fetcher=metadata_fetcher, probe_timeout_s=metadata_timeout_s)
        if meta_cacheable:
            with _CONTEXT_CACHE_LOCK:
                _METADATA_PROBE_VALUE = detected
                _METADATA_PROBE_DONE = True

    if detected is not None:
        result = detected
    else:
        project = zone = region = None
        source = "none"
        with suppress(StorageConfigError):
            if (cfg := storage_store.load_if_exists()) is not None:
                if cfg.project is not None:
                    project = cfg.project
                    source = "storage-config"
                if len(cfg.regional) == 1:
                    region = next(iter(cfg.regional))
                    source = source if source != "none" else "storage-config"
        for src, reader in (
            ("gcp-native-runtime", _read_native_runtime_project),
            ("autoscale-defaults", _read_autoscale_defaults_project),
        ):
            if project is None and (found := reader(home)) is not None:
                project, source = found, (source if source != "none" else src)
        if allow_gcloud and (project is None or (zone is None and region is None)):
            runner = gcloud_runner or _default_gcloud_runner
            vals: dict[str, str | None] = {"project": project, "compute/zone": zone, "compute/region": region}
            for prop, validator in (
                ("project", _naming.validate_project_id),
                ("compute/zone", _naming.validate_zone),
                ("compute/region", _naming.validate_region),
            ):
                if vals[prop] is not None:
                    continue
                rc, out = runner(("config", "get-value", prop), gcloud_timeout_s)
                if rc < 0:
                    break
                if rc == 0 and (val := _safe_validate(out, validator)) is not None:
                    vals[prop] = val
                    if prop == "compute/zone":
                        vals["compute/region"] = _naming.zone_to_region(val)
                    source = source if source != "none" else "gcloud"
            project = vals["project"]
            zone = vals["compute/zone"]
            region = vals["compute/region"]
        result = GcpContext(False, project, zone, region, None, source)

    if use_cache:
        with _CONTEXT_CACHE_LOCK:
            _CONTEXT_CACHE[cache_key] = result
    return result


def select_preferred_gcp_project(
    available_projects: tp.Sequence[str], *, config_path: Path | str | None = None, allow_gcloud: bool = True
) -> str | None:
    """Pick the active GCP project present in ``available_projects``, falling back to ``[0]``."""
    if len(available_projects) <= 1:
        return available_projects[0] if available_projects else None
    allowed = set(available_projects)
    if (runtime_project := _read_native_runtime_project(Path.home())) in allowed:
        return runtime_project
    with suppress(StorageConfigError):
        if (cfg := StorageConfigStore(config_path).load_if_exists()) is not None and cfg.project in allowed:
            return cfg.project
    if (detected := detect_gcp_context(config_path=config_path, allow_gcloud=allow_gcloud).project) in allowed:
        return detected
    return available_projects[0]


class _DefaultGcpTokenProvider:
    """Thread-safe OAuth access token provider (GCE metadata -> gcloud fallback)."""

    def __init__(
        self,
        *,
        metadata_fetcher: MetadataFetcher | None = None,
        gcloud_runner: GcloudRunner | None = None,
        metadata_timeout_s: float = _DEFAULT_METADATA_PROBE_TIMEOUT_S,
        gcloud_timeout_s: float = _DEFAULT_GCLOUD_TOKEN_TIMEOUT_S,
    ) -> None:
        self._metadata_fetcher = metadata_fetcher
        self._gcloud_runner = gcloud_runner
        self._metadata_timeout_s = metadata_timeout_s
        self._gcloud_timeout_s = gcloud_timeout_s
        self._lock = threading.Lock()
        self._cached_token: str | None = None
        self._expires_at = 0.0
        self._metadata_available: bool | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._cached_token = None
            self._expires_at = 0.0

    def __call__(self) -> str:
        with self._lock:
            now = time.monotonic()
            if self._cached_token is not None and now < self._expires_at:
                return self._cached_token
            if (token_and_ttl := self._try_metadata_locked() or self._try_gcloud_locked()) is None:
                raise StorageAuthError(
                    "could not obtain a GCP access token from GCE metadata or `gcloud auth print-access-token`"
                )
            self._cached_token, ttl = token_and_ttl
            self._expires_at = now + ttl
            return self._cached_token

    def _try_metadata_locked(self) -> tuple[str, float] | None:
        if self._metadata_available is False:
            return None
        timeout = _DEFAULT_METADATA_READ_TIMEOUT_S if self._metadata_available else self._metadata_timeout_s
        fetcher = self._metadata_fetcher or _default_metadata_fetcher
        result = fetcher(f"{_METADATA_IP_ROOT}/instance/service-accounts/default/token", timeout)
        if result is None or result[0] != 200 or not _rg._is_google_metadata_response(result[1]):
            self._metadata_available = False if self._metadata_available is None else self._metadata_available
            return None
        if (parsed := _rg._parse_metadata_token_payload(result[2])) is not None:
            self._metadata_available = True
        return parsed

    def _try_gcloud_locked(self) -> tuple[str, float] | None:
        rc, out = (self._gcloud_runner or _default_gcloud_runner)(("auth", "print-access-token"), self._gcloud_timeout_s)
        token = out.splitlines()[0].strip() if rc == 0 and out else ""
        return (token, _GCLOUD_TOKEN_TTL_S) if _rg._valid_bearer_token(token) else None


def default_gcp_token_provider(
    *, metadata_fetcher: MetadataFetcher | None = None, gcloud_runner: GcloudRunner | None = None
) -> TokenProvider:
    """Return a cached stdlib GCP OAuth token provider (GCE metadata -> gcloud)."""
    return _DefaultGcpTokenProvider(metadata_fetcher=metadata_fetcher, gcloud_runner=gcloud_runner)


def _normalize_gcs_labels(labels: tp.Mapping[str, str] | None) -> dict[str, str]:
    if not labels:
        return {}
    return {
        k: v
        for raw_k, raw_v in labels.items()
        if isinstance(raw_k, str)
        and isinstance(raw_v, str)
        and _GCS_LABEL_KEY_RE.fullmatch(k := raw_k.strip().lower())
        and _GCS_LABEL_VAL_RE.fullmatch(v := raw_v.strip().lower())
    }


class GcsBucketBackend:
    """Stdlib-only GCS JSON API backend for inspecting, listing, and creating buckets."""

    def __init__(
        self,
        *,
        token_provider: TokenProvider | None = None,
        transport: Transport | None = None,
        timeout_s: float = _DEFAULT_API_TIMEOUT_S,
        gcloud_runner: GcloudRunner | None = None,
        gsutil_runner: GcloudRunner | None = None,
    ) -> None:
        self._default_token_provider = _DefaultGcpTokenProvider() if token_provider is None else None
        self._token_provider: TokenProvider = token_provider or self._default_token_provider  # type: ignore[assignment]
        self._timeout_s = float(timeout_s)
        self._transport = transport
        self._gcloud_runner = gcloud_runner or _default_gcloud_runner
        self._gsutil_runner = gsutil_runner or _default_gsutil_runner
        self._allow_cli_fallback = transport is None or gcloud_runner is not None or gsutil_runner is not None

    def _send(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None = None
    ) -> tuple[int, tp.Mapping[str, str], bytes]:
        try:
            if self._transport is not None:
                status, resp_headers, payload = self._transport(method, url, headers, body)
            else:
                status, resp_headers, payload = _rg._urllib_request(
                    method, url, headers, body, timeout_s=self._timeout_s, max_bytes=_MAX_API_RESPONSE_BYTES
                )
        except ValueError:
            msg = (
                "GCS API response exceeded size limit"
                if self._transport is None
                else f"GCS {method} request failed due to transport error"
            )
            raise StorageBackendError(msg) from None
        except (_rg.CrossRegionTransferError, StorageBackendError):
            raise
        except Exception:
            raise StorageBackendError(f"GCS {method} request failed due to transport error") from None
        if len(payload) > _MAX_API_RESPONSE_BYTES:
            raise StorageBackendError("GCS API response exceeded size limit")
        return status, resp_headers, payload

    def _auth_headers(self, *, refresh: bool = False) -> dict[str, str]:
        if refresh and self._default_token_provider is not None:
            self._default_token_provider.invalidate()
        try:
            token = self._token_provider()
        except StorageAuthError:
            raise
        except Exception:
            raise StorageAuthError("could not obtain a GCS access token") from None
        if not _rg._valid_bearer_token(token):
            raise StorageAuthError("GCS token provider returned an invalid access token")
        return {"Authorization": f"Bearer {token}"}

    def _api_call(
        self, method: str, path: str, *, query: dict[str, str] | None = None, json_body: dict[str, object] | None = None
    ) -> tuple[int, tp.Mapping[str, str], bytes]:
        url = f"{_GCS_API_ROOT}{path}" + (f"?{urlencode(query)}" if query else "")
        extra = {"Content-Type": "application/json"} if json_body is not None else {}
        body = json.dumps(json_body, separators=(",", ":")).encode("utf-8") if json_body is not None else None
        with _rg._bypass_region_guard():
            status, headers, payload = self._send(method, url, {**self._auth_headers(), **extra}, body)
            if status == 401 and self._default_token_provider is not None:
                status, headers, payload = self._send(method, url, {**self._auth_headers(refresh=True), **extra}, body)
        return status, headers, payload

    def _run_cli_pair(self, gcloud_args: tuple[str, ...], gsutil_args: tuple[str, ...]) -> bool:
        return any(
            runner(args, _DEFAULT_GCLOUD_STORAGE_TIMEOUT_S)[0] == 0
            for runner, args in ((self._gcloud_runner, gcloud_args), (self._gsutil_runner, gsutil_args))
        )

    def bucket_exists(self, bucket: str) -> bool:
        return self.get_bucket(bucket) is not None

    def list_buckets(self, project: str) -> tuple[BucketInfo, ...]:
        """List accessible GCS buckets in ``project`` (JSON API -> ``gcloud`` -> ``gsutil``)."""
        norm_project = _naming.validate_project_id(project)
        try:
            buckets: list[BucketInfo] = []
            page_token: str | None = None
            for _ in range(_MAX_LIST_PAGES):
                params = {"project": norm_project, "projection": "noAcl"}
                if page_token:
                    params["pageToken"] = page_token
                status, _, payload = self._api_call("GET", "/b", query=params)
                if status != 200:
                    raise StorageBackendError(f"GCS bucket listing for project {norm_project!r} returned HTTP {status}")
                decoded = _decode_json_object(payload, "bucket list")
                if isinstance(items := decoded.get("items"), list):
                    buckets.extend(_parse_bucket_list(items, "<list>"))
                next_token = decoded.get("nextPageToken")
                if not isinstance(next_token, str) or not next_token:
                    break
                page_token = next_token
            return tuple(buckets)
        except (StorageAuthError, StorageBackendError):
            if not self._allow_cli_fallback:
                raise
        rc, out = self._gcloud_runner(
            tuple(f"storage buckets list --project {norm_project} --format=json".split()),
            _DEFAULT_GCLOUD_STORAGE_TIMEOUT_S,
        )
        if rc == 0 and out:
            with suppress(json.JSONDecodeError):
                if isinstance(decoded_list := json.loads(out), list):
                    return tuple(_parse_bucket_list(decoded_list, "<gcloud>"))
        rc_gs, out_gs = self._gsutil_runner(("ls", "-L", "-p", norm_project), _DEFAULT_GCLOUD_STORAGE_TIMEOUT_S)
        return _parse_gsutil_buckets_output(out_gs) if rc_gs == 0 and out_gs else ()

    def get_bucket(self, bucket: str) -> BucketInfo | None:
        """Inspect a GCS bucket; returns ``None`` on 404 and raises on 403/other errors."""
        norm_bucket = _naming.validate_bucket_name(bucket)
        status, _, payload = self._api_call("GET", f"/b/{quote(norm_bucket, safe='')}")
        if status == 404:
            return None
        if status == 403:
            raise BucketNameConflictError(
                f"GCS bucket {norm_bucket!r} is inaccessible or owned by another project (HTTP 403)"
            )
        if status != 200:
            raise StorageBackendError(f"GCS bucket lookup for {norm_bucket!r} returned HTTP {status}")
        info = _parse_bucket_document(
            _decode_json_object(payload, f"bucket {norm_bucket!r}"), expected_name=norm_bucket, created=False
        )
        loc = _rg.BucketLocation(info.name, info.location, info.location_type, info.data_locations)
        _rg.enforce_gcs_access(f"gs://{info.name}", operation="gcs_backend.get_bucket", bucket_location=loc)
        return info

    def create_bucket(
        self,
        bucket: str,
        *,
        project: str,
        location: str,
        storage_class: str = "STANDARD",
        uniform_access: bool = True,
        labels: tp.Mapping[str, str] | None = None,
    ) -> BucketInfo:
        """Create a GCS bucket via the JSON API (or ``gcloud``/``gsutil`` fallback)."""
        norm_bucket = _naming.validate_bucket_name(bucket)
        norm_project = _naming.validate_project_id(project)
        norm_location = _naming.validate_location(location)
        if (norm_class := storage_class.strip().upper()) not in _VALID_STORAGE_CLASSES:
            raise ValueError(f"unsupported GCS storage_class {storage_class!r}")
        if not isinstance(uniform_access, bool):
            raise ValueError("uniform_access must be a boolean")
        norm_labels = _normalize_gcs_labels(labels)
        loc_type = _rg._infer_location_type(norm_location)
        loc = _rg.BucketLocation(norm_bucket, norm_location, loc_type)
        _rg.enforce_gcs_access(f"gs://{norm_bucket}", operation="gcs_backend.create_bucket", bucket_location=loc)
        payload_doc: dict[str, object] = {
            "name": norm_bucket,
            "location": norm_location.upper(),
            "storageClass": norm_class,
            "iamConfiguration": {"uniformBucketLevelAccess": {"enabled": uniform_access}},
            **({"labels": norm_labels} if norm_labels else {}),
        }
        try:
            status, _, payload = self._api_call("POST", "/b", query={"project": norm_project}, json_body=payload_doc)
        except StorageAuthError:
            if not self._allow_cli_fallback:
                raise
            gcloud_args = tuple(
                f"storage buckets create gs://{norm_bucket} --project {norm_project} --location {norm_location} "
                f"--default-storage-class {norm_class}".split()
                + (["--uniform-bucket-level-access"] if uniform_access else [])
            )
            gsutil_args = tuple(
                f"mb -p {norm_project} -l {norm_location} -c {norm_class} -b {'on' if uniform_access else 'off'} "
                f"gs://{norm_bucket}".split()
            )
            if not self._run_cli_pair(gcloud_args, gsutil_args):
                raise
            if norm_labels:
                self.set_bucket_labels(norm_bucket, norm_labels)
            l_items = tuple(sorted(norm_labels.items()))
            return BucketInfo(norm_bucket, norm_location, None, norm_class, uniform_access, True, loc_type, (), l_items)

        if status in {200, 201}:
            return _parse_bucket_document(
                _decode_json_object(payload, f"bucket {norm_bucket!r}"), expected_name=norm_bucket, created=True
            )
        if status == 409:
            with suppress(BucketNameConflictError):
                if (existing := self.get_bucket(norm_bucket)) is not None and existing.location == norm_location:
                    return existing
            raise BucketNameConflictError(f"GCS bucket name {norm_bucket!r} is already taken (HTTP 409)")
        if status == 403:
            raise BucketNameConflictError(f"GCS bucket creation for {norm_bucket!r} was denied (HTTP 403)")
        raise StorageBackendError(f"GCS bucket creation for {norm_bucket!r} returned HTTP {status}")

    def set_bucket_labels(self, bucket: str, labels: tp.Mapping[str, str]) -> bool:
        """Best-effort label update on ``bucket``; returns ``False`` if denied or unavailable."""
        norm_bucket = _naming.validate_bucket_name(bucket)
        if not (norm_labels := _normalize_gcs_labels(labels)):
            return False
        with suppress(StorageAuthError, StorageBackendError):
            if self._api_call("PATCH", f"/b/{quote(norm_bucket, safe='')}", json_body={"labels": norm_labels})[0] == 200:
                return True
        if not self._allow_cli_fallback:
            return False
        items = sorted(norm_labels.items())
        kv = ",".join(f"{k}={v}" for k, v in items)
        gcloud_args = ("storage", "buckets", "update", f"gs://{norm_bucket}", f"--update-labels={kv}")
        gsutil_args = ("label", "ch", *(t for k, v in items for t in ("-l", f"{k}:{v}")), f"gs://{norm_bucket}")
        return self._run_cli_pair(gcloud_args, gsutil_args)


def _decode_json_object(payload: bytes, context: str) -> dict[str, object]:
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StorageBackendError(f"GCS returned malformed JSON for {context}") from None
    if not isinstance(decoded, dict):
        raise StorageBackendError(f"GCS returned non-object response for {context}")
    return decoded


def _parse_bucket_document(decoded: tp.Mapping[str, object], *, expected_name: str, created: bool) -> BucketInfo:
    name = decoded.get("name")
    loc_fields = _rg._parse_bucket_location_fields(decoded)
    if not isinstance(name, str) or loc_fields is None:
        raise StorageBackendError(f"GCS metadata for bucket {expected_name!r} omitted name or location")
    project_number = decoded.get("projectNumber") or decoded.get("project_number")
    storage_class = decoded.get("storageClass") or decoded.get("storage_class") or decoded.get("default_storage_class")
    ubla = True
    if isinstance(iam := decoded.get("iamConfiguration"), dict):
        if isinstance(u := iam.get("uniformBucketLevelAccess"), dict) and isinstance(u.get("enabled"), bool):
            ubla = u["enabled"]
    elif isinstance(decoded.get("uniform_bucket_level_access"), bool):
        ubla = bool(decoded["uniform_bucket_level_access"])
    raw_labels = decoded.get("labels")
    labels = tuple(sorted((_normalize_gcs_labels(raw_labels) if isinstance(raw_labels, tp.Mapping) else {}).items()))
    bkt = _naming.validate_bucket_name(name)
    loc = _naming.validate_location(loc_fields[0])
    pnum = str(project_number) if project_number is not None else None
    scls = str(storage_class).upper() if isinstance(storage_class, str) and storage_class else "STANDARD"
    return BucketInfo(bkt, loc, pnum, scls, ubla, created, loc_fields[1], loc_fields[2], labels)


def _parse_bucket_list(items: list[tp.Any], expected_name: str) -> list[BucketInfo]:
    out: list[BucketInfo] = []
    for item in items:
        if isinstance(item, dict):
            with suppress(StorageBackendError, ValueError):
                out.append(_parse_bucket_document(item, expected_name=expected_name, created=False))
    return out


def _parse_gsutil_buckets_output(raw_output: str) -> tuple[BucketInfo, ...]:
    records: list[dict[str, tp.Any]] = []
    in_labels = False
    for raw_line in raw_output.splitlines():
        line = raw_line.rstrip()
        if line.startswith("gs://") and ":" in line[5:]:
            in_labels = False
            records.append({"name": line.removeprefix("gs://").split(":", 1)[0].strip().rstrip("/"), "labels": {}})
        elif records:
            rec = records[-1]
            stripped = line.strip()
            if in_labels:
                if stripped.startswith("}"):
                    in_labels = False
                elif m := _GSUTIL_LABEL_RE.match(stripped):
                    rec["labels"][m.group(1)] = m.group(2)
            elif (parts := stripped.partition(":"))[1]:
                key = parts[0]
                val = parts[2].strip()
                if (field := _GSUTIL_SCALAR_KEYS.get(key)) is not None:
                    rec[field] = val or ("STANDARD" if field == "storage_class" else val)
                elif key in {"Bucket Policy Only enabled", "Uniform bucket-level access"} and val.lower() in {
                    "true",
                    "false",
                }:
                    rec["uniform_bucket_level_access"] = val.lower() == "true"
                elif key == "Labels" and val.startswith("{"):
                    if not val.endswith("}"):
                        in_labels = True
                    else:
                        with suppress(json.JSONDecodeError):
                            if isinstance(dec := json.loads(val), dict):
                                rec["labels"].update({str(k): str(v) for k, v in dec.items()})
    return tuple(_parse_bucket_list([r for r in records if r.get("name") and r.get("location")], "<gsutil>"))
