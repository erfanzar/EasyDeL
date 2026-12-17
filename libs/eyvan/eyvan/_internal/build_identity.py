# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Content-hashed build identity of the running Eyvan package."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import typing as tp
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from eyvan._version import __version__ as _VERSION

_IGNORED_DIRECTORIES = frozenset({"__pycache__"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")
_CHUNK_BYTES = 1 << 20
_MAX_FILES = 20_000


class Origin(tp.NamedTuple):
    kind: str
    detail: str


@dataclass(frozen=True, slots=True)
class BuildIdentity:
    """One process's statement of what code tree it is running."""

    version: str
    origin: str
    origin_detail: str
    source_digest: str | None
    digest_detail: str
    file_count: int
    python: str
    platform: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def matches(self, other: BuildIdentity | tp.Mapping[str, object]) -> bool | None:
        mine = self.source_digest
        theirs = other.source_digest if isinstance(other, BuildIdentity) else other.get("source_digest")
        if not mine or not isinstance(theirs, str) or not theirs:
            return None
        return mine == theirs


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _origin(root: Path) -> Origin:
    try:
        distribution = metadata.distribution("eyvan")
    except metadata.PackageNotFoundError:
        return Origin("source", f"no installed distribution provides this package; imported from {root}")
    except Exception as error:  # pragma: no cover
        return Origin("unknown", f"the installed distribution could not be read: {error}")
    try:
        raw = distribution.read_text("direct_url.json")
    except Exception:  # pragma: no cover
        raw = None
    if raw:
        try:
            direct = json.loads(raw)
        except ValueError:
            return Origin("unknown", "the distribution records an unreadable direct_url.json")
        info = direct.get("dir_info") if isinstance(direct, dict) else None
        if isinstance(info, dict) and info.get("editable") is True:
            return Origin("editable", f"an editable install of {direct.get('url', 'an unrecorded directory')}")
        return Origin("wheel", f"installed from {direct.get('url', 'an unrecorded location')}")
    return Origin("wheel", "installed from a package index or a built wheel")


def _digest_tree(root: Path) -> tuple[str | None, str, int]:
    """Hash every source/data file under ``root``, or return ``None`` with a reason."""

    def enumeration_failed(error: OSError) -> tp.NoReturn:
        raise error

    entries: list[Path] = []
    try:
        for directory, subdirectories, filenames in os.walk(root, followlinks=False, onerror=enumeration_failed):
            subdirectories[:] = sorted(name for name in subdirectories if name not in _IGNORED_DIRECTORIES)
            for filename in sorted(filenames):
                if filename.endswith(_IGNORED_SUFFIXES):
                    continue
                entries.append(Path(directory) / filename)
                if len(entries) > _MAX_FILES:
                    return None, f"the package tree at {root} holds more than {_MAX_FILES} files", 0
    except OSError as error:
        return None, f"the package tree could not be enumerated ({type(error).__name__})", 0

    digest = hashlib.sha256()
    for path in sorted(entries, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        file_hash = hashlib.sha256()
        try:
            with open(path, "rb") as handle:
                while chunk := handle.read(_CHUNK_BYTES):
                    file_hash.update(chunk)
        except OSError as error:
            return None, f"{relative} could not be read: {error}", 0
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.digest())
    return f"sha256:{digest.hexdigest()}", "", len(entries)


def compute_build_identity(root: Path) -> BuildIdentity:
    """Return the build identity of the package rooted at ``root``."""

    origin = _origin(root)
    source_digest, digest_detail, file_count = _digest_tree(root)
    try:
        version = metadata.version("eyvan")
    except metadata.PackageNotFoundError:
        version = _VERSION
    return BuildIdentity(
        version=version,
        origin=origin.kind,
        origin_detail=origin.detail,
        source_digest=source_digest,
        digest_detail=digest_detail,
        file_count=file_count,
        python=platform.python_version(),
        platform=f"{sys.platform}-{platform.machine()}",
    )


@lru_cache(maxsize=1)
def build_identity() -> BuildIdentity:
    """Return this process's cached build identity."""

    return compute_build_identity(_package_root())


__all__ = ["BuildIdentity", "build_identity", "compute_build_identity"]
