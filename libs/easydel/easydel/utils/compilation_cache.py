# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automatic resolution of JAX's persistent compilation cache directory (explicit, existing, or GCP bucket)."""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import typing as tp
import urllib.request

from eformer.loggings import get_logger

logger = get_logger("CompilationCache")

BUCKET_PREFIX = "easydel-caching"
OBJECT_LIFETIME_DAYS = 90
_METADATA_URL = "http://169.254.169.254/computeMetadata/v1/"
_STORAGE_URL = "https://storage.googleapis.com/storage/v1/b"
_resolved: dict[str, str | None] = {}


@dataclasses.dataclass(frozen=True)
class GcpLocation:
    """Google Cloud project and region for the current process."""

    project_id: str
    project_number: str
    region: str


class BucketStore(tp.Protocol):
    """Minimal Cloud Storage bucket protocol used by the cache resolver."""

    def get(self, bucket: str) -> dict[str, tp.Any] | None: ...
    def create(self, bucket: str, *, project_id: str, region: str) -> None: ...


def _metadata(path: str, timeout_s: float) -> str | None:
    try:
        req = urllib.request.Request(_METADATA_URL + path, headers={"Metadata-Flavor": "Google"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read().decode().strip() or None
    except Exception:
        return None


def detect_gcp(
    *, fetch: tp.Callable[[str, float], str | None] = _metadata, timeout_s: float = 1.0
) -> GcpLocation | None:
    """Return this VM's GCP project and region from GCE metadata, or ``None`` off GCP."""
    if not (zone := fetch("instance/zone", timeout_s)):
        return None
    project_id, project_number = fetch("project/project-id", timeout_s), fetch("project/numeric-project-id", timeout_s)
    zone_name = zone.rsplit("/", 1)[-1]
    region = zone_name.rsplit("-", 1)[0] if zone_name.count("-") >= 2 else ""
    return GcpLocation(project_id, project_number, region) if (project_id and project_number and region) else None


class GcsBuckets:
    """Cloud Storage JSON API client using the process's default Google credentials."""

    def __init__(self, timeout_s: float = 15.0):
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_write"])
        self._session, self._timeout_s = AuthorizedSession(credentials), timeout_s

    def get(self, bucket: str) -> dict[str, tp.Any] | None:
        resp = self._session.get(f"{_STORAGE_URL}/{bucket}", timeout=self._timeout_s)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    def create(self, bucket: str, *, project_id: str, region: str) -> None:
        body = {
            "name": bucket,
            "location": region.upper(),
            "storageClass": "STANDARD",
            "labels": {"created-by": "easydel"},
            "iamConfiguration": {"uniformBucketLevelAccess": {"enabled": True}, "publicAccessPrevention": "enforced"},
            "lifecycle": {"rule": [{"action": {"type": "Delete"}, "condition": {"age": OBJECT_LIFETIME_DAYS}}]},
        }
        resp = self._session.post(_STORAGE_URL, params={"project": project_id}, json=body, timeout=self._timeout_s)
        if resp.status_code != 409:
            resp.raise_for_status()


def cache_namespace(model: tp.Any) -> str:
    """Return a directory-safe namespace for ``model`` (path basename or class name)."""
    raw = model if isinstance(model, str) else str(getattr(getattr(model, "config", None), "_name_or_path", "") or "")
    name = raw.rstrip("/").rsplit("/", 1)[-1] or ("" if isinstance(model, str) else type(model).__name__)
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")[:100] or "default"


def bucket_name(location: GcpLocation) -> str:
    """Return ``easydel-caching-<region>-<project_number>``."""
    return f"{BUCKET_PREFIX}-{location.region}-{location.project_number}"


def _owned_bucket(store: BucketStore, location: GcpLocation) -> str | None:
    name = bucket_name(location)
    if (metadata := store.get(name)) is None:
        store.create(name, project_id=location.project_id, region=location.region)
        logger.info(f"created gs://{name} for the JAX compilation cache")
        metadata = store.get(name)
    if (owner := str((metadata or {}).get("projectNumber", ""))) != location.project_number:
        logger.warning(
            f"gs://{name} belongs to project {owner or '?'}, not {location.project_number}; JAX would run "
            "executables from it, so it is not used for the compilation cache"
        )
        return None
    return name


def resolve_gcs_cache_dir(
    namespace: str,
    *,
    locate: tp.Callable[[], GcpLocation | None] = detect_gcp,
    store_factory: tp.Callable[[], BucketStore] = GcsBuckets,
    jax_version: str | None = None,
) -> str | None:
    """Return the GCP GCS cache directory for ``namespace``, or ``None`` when unavailable."""
    if (location := locate()) is None:
        return None
    if importlib.util.find_spec("etils") is None:
        logger.warning("on Google Cloud but etils[epath] is not installed, so JAX cannot use a gs:// cache")
        return None
    try:
        bucket = _owned_bucket(store_factory(), location)
    except Exception as exc:
        logger.warning(f"cache bucket {bucket_name(location)} unavailable ({type(exc).__name__}: {exc}); skipping cache")
        return None
    if bucket is None:
        return None
    if jax_version is None:
        import jax

        jax_version = jax.__version__
    return f"gs://{bucket}/jax-{jax_version}/{namespace}"


def configure_compilation_cache(namespace: str, explicit: str | None = None) -> str | None:
    """Configure JAX's persistent compilation cache (explicit > existing > auto GCP) and return its path."""
    import jax
    from jax.experimental.compilation_cache import compilation_cache as jax_cache

    current = jax.config.jax_compilation_cache_dir
    if explicit:
        if current != explicit:
            if current:
                jax_cache.reset_cache()
            jax_cache.set_cache_dir(explicit)
            logger.info(f"JAX compilation cache: {explicit} (configured)")
        return explicit
    if current or not jax.config.jax_enable_compilation_cache:
        return current or None
    if namespace not in _resolved:
        _resolved[namespace] = resolve_gcs_cache_dir(namespace)
    if path := _resolved[namespace]:
        jax_cache.set_cache_dir(path)
        logger.info(f"JAX compilation cache: {path} (Google Cloud, automatic)")
    return path
