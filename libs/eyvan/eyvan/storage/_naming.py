# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bucket naming policies, GCP location validation, and safe GCS path helpers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlsplit

MAX_BUCKET_LENGTH = 63
MIN_BUCKET_LENGTH = 3

_ZONE_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z][a-z0-9]*$")
_REGION_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")
_MULTI_REGION_RE = re.compile(r"^[a-z]{2,4}[0-9]?$")
_PROJECT_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_GENERATED_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,61}[a-z0-9]$")
_PREFIX_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9_-]+")
_COLLAPSE_SEP_RE = re.compile(r"[-_]{2,}")
_SCOPE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FORBIDDEN_PATH_CHARS = frozenset({"\\", "\x00", "?", "#"})


class StorageUri(str):
    """A validated ``gs://`` URI string supporting safe ``/`` path chaining."""

    def __truediv__(self, part: str) -> StorageUri:
        return StorageUri(join_storage_path(str(self), part))


def _clean_lower(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value.strip().lower()


def _reject_zone(raw: str, cleaned: str, noun: str, kw: str) -> None:
    if _ZONE_RE.fullmatch(cleaned):
        derived = cleaned.rsplit("-", 1)[0]
        raise ValueError(f"{raw!r} is a GCP zone, not a {noun}; pass zone={cleaned!r} or {kw}={derived!r}")


def validate_project_id(project: str) -> str:
    """Validate and normalize a 6-30 character lowercase GCP project ID."""
    cleaned = _clean_lower(project, "GCP project ID")
    if cleaned.startswith("gs://"):
        raise ValueError(f"GCP project must be a project ID, not a GCS URI ({project!r})")
    if not _PROJECT_RE.fullmatch(cleaned):
        raise ValueError(
            f"invalid GCP project ID {project!r}: expected 6-30 lowercase letters, digits, or hyphens "
            "starting with a letter and ending with a letter or digit"
        )
    return cleaned


def validate_zone(zone: str) -> str:
    """Validate and normalize a GCP zone name (e.g. ``us-central2-b``)."""
    cleaned = _clean_lower(zone, "GCP zone")
    if not _ZONE_RE.fullmatch(cleaned):
        raise ValueError(f"invalid GCP zone {zone!r}: expected a zone such as 'us-central2-b'")
    return cleaned


def zone_to_region(zone: str) -> str:
    """Derive a normalized GCP region from a zone name or full zone resource path."""
    if not isinstance(zone, str) or not zone.strip():
        raise ValueError("GCP zone must be a non-empty string")
    return validate_region(validate_zone(zone.strip().rstrip("/").rsplit("/", 1)[-1]).rsplit("-", 1)[0])


def validate_region(region: str) -> str:
    """Validate and normalize a single-region GCP location (e.g. ``us-central2``)."""
    cleaned = _clean_lower(region, "GCP region")
    _reject_zone(region, cleaned, "region", "region")
    if not _REGION_RE.fullmatch(cleaned):
        raise ValueError(f"invalid GCP region {region!r}: expected a region such as 'us-central2'")
    return cleaned


def validate_location(location: str) -> str:
    """Validate a GCS bucket location (single region or multi/dual-region)."""
    cleaned = _clean_lower(location, "GCS location")
    _reject_zone(location, cleaned, "bucket location", "location")
    if _REGION_RE.fullmatch(cleaned) or _MULTI_REGION_RE.fullmatch(cleaned):
        return cleaned
    raise ValueError(f"invalid GCS bucket location {location!r}: expected a region (e.g. 'us-central1') or 'us'/'eu'")


def validate_bucket_name(bucket: str) -> str:
    """Validate a GCS bucket name (3-63 chars, lowercase letters/digits/``._-``)."""
    if not isinstance(bucket, str):
        raise ValueError("GCS bucket name must be a string")
    cleaned = bucket.strip()
    if not cleaned or cleaned != cleaned.lower():
        raise ValueError(f"invalid GCS bucket name {bucket!r}: bucket names must be lowercase without whitespace")
    if cleaned.startswith("gs://"):
        raise ValueError(f"expected a GCS bucket name without 'gs://', got {bucket!r}")
    if (
        not (MIN_BUCKET_LENGTH <= len(cleaned) <= MAX_BUCKET_LENGTH)
        or not _BUCKET_RE.fullmatch(cleaned)
        or any(bad in cleaned for bad in ("..", ".-", "-.", "\x00"))
    ):
        raise ValueError(
            f"invalid GCS bucket name {bucket!r}: expected 3-63 lowercase letters, digits, '_', '-', or '.' "
            "starting and ending with a letter or digit"
        )
    return cleaned


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Parse ``gs://bucket[/prefix]`` into ``(bucket, normalized_prefix)``."""
    if not isinstance(uri, str) or not uri.strip() or uri != uri.strip() or "\x00" in uri:
        raise ValueError("GCS URI must be a non-empty trimmed string")
    parsed = urlsplit(uri)
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"invalid GCS URI {uri!r}: expected gs://bucket[/prefix] without query or fragment")
    bucket = validate_bucket_name(parsed.netloc)
    raw_path = parsed.path.strip("/")
    return bucket, validate_relative_path(raw_path) if raw_path else ""


def validate_relative_path(path: str, *, allow_empty: bool = False) -> str:
    """Validate a relative POSIX object path, rejecting traversal and unsafe characters."""
    if not isinstance(path, str):
        raise ValueError("storage path segment must be a string")
    if path == "" and allow_empty:
        return ""
    if path.startswith("/"):
        raise ValueError(f"storage path segment must be relative, got {path!r}")
    if not path or any(ch in path for ch in _FORBIDDEN_PATH_CHARS) or not (stripped := path.rstrip("/")):
        raise ValueError(f"invalid storage path {path!r}")
    parts = stripped.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"invalid storage path {path!r}: '.' and '..' and empty segments are forbidden")
    return str(PurePosixPath(*parts))


def validate_scope_segment(value: str, *, field_name: str = "scope") -> str:
    """Validate a single tracking scope segment (org or project)."""
    if not isinstance(value, str) or not _SCOPE_SEGMENT_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(
            f"invalid {field_name} {value!r}: use 1-128 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return value


def join_storage_path(base_uri: str, *parts: str) -> str:
    """Safely join relative object path segments onto a ``gs://`` URI."""
    bucket, prefix = parse_gcs_uri(base_uri)
    all_parts = [part for part in (prefix, *(validate_relative_path(part) for part in parts)) if part]
    return f"gs://{bucket}/{'/'.join(all_parts)}" if all_parts else f"gs://{bucket}"


def slugify_project(project: str) -> str:
    """Convert a GCP project identifier into a valid lowercase GCS bucket slug."""
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project must be a non-empty string")
    cleaned = _COLLAPSE_SEP_RE.sub("-", _SLUG_UNSAFE_RE.sub("-", project.strip().lower())).strip("-_")
    if not cleaned:
        raise ValueError(f"cannot derive a GCS bucket slug from project {project!r}")
    return cleaned


def _bounded_bucket_name(prefix: str, suffix: str, *, salt: str | None = None) -> str:
    base = f"{prefix}_{suffix}" if suffix else prefix
    if salt is None and len(base) <= MAX_BUCKET_LENGTH and _GENERATED_BUCKET_RE.fullmatch(base):
        return validate_bucket_name(base)
    digest = hashlib.sha256((f"{base}:{salt}" if salt is not None else base).encode("utf-8")).hexdigest()[:6]
    max_head = MAX_BUCKET_LENGTH - len(digest) - 1
    head = base[:max_head].rstrip("-_")
    return validate_bucket_name(f"{head if head and head[0].isalnum() else prefix[:max_head].rstrip('-_')}_{digest}")


@dataclass(frozen=True, slots=True)
class BucketNamingPolicy:
    """Customizable policy generating GCS bucket name candidates for Eyvan."""

    regional_prefix: str = "eyvan"
    monitoring_prefix: str = "eyvan_monitoring"
    default_monitoring_location: str = "us-central1"
    default_monitoring_path_prefix: str = "tracking"

    def __post_init__(self) -> None:
        for attr in ("regional_prefix", "monitoring_prefix"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not _PREFIX_RE.fullmatch(val):
                raise ValueError(f"{attr} must match [a-z0-9][a-z0-9_-]{{0,30}}, got {val!r}")
        object.__setattr__(self, "default_monitoring_location", validate_location(self.default_monitoring_location))
        mon_prefix = validate_relative_path(self.default_monitoring_path_prefix, allow_empty=True)
        object.__setattr__(self, "default_monitoring_path_prefix", mon_prefix)

    @staticmethod
    def _slug_candidates(prefix: str, project: str, salt: str, *, base: str | None = None) -> tuple[str, ...]:
        slug = slugify_project(project)
        cands = (
            *((base,) if base is not None else ()),
            _bounded_bucket_name(prefix, slug),
            _bounded_bucket_name(prefix, slug, salt=salt),
        )
        return tuple(dict.fromkeys(cands))

    def regional_candidates(self, region: str, *, project: str | None = None) -> tuple[str, ...]:
        """Return ordered bucket name candidates for regional storage in ``region``."""
        norm_region = validate_region(region)
        base = _bounded_bucket_name(self.regional_prefix, norm_region)
        if not project:
            return (base,)
        return self._slug_candidates(
            f"{self.regional_prefix}_{norm_region}", project, f"{project}:{norm_region}", base=base
        )

    def monitoring_candidates(self, *, project: str | None = None, location: str | None = None) -> tuple[str, ...]:
        """Return ordered bucket name candidates for the default monitoring store."""
        if location is not None:
            validate_location(location)
        if not project:
            return (validate_bucket_name(self.monitoring_prefix),)
        return self._slug_candidates(self.monitoring_prefix, project, f"monitoring:{project}")


DEFAULT_NAMING_POLICY = BucketNamingPolicy()
