# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded, resumable, digest-verified asset staging on a worker or agent host."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from eyvan._internal.compat import StrEnum
from eyvan._internal.workspace import create_private_directory

logger = logging.getLogger(__name__)
STAGE_DIRECTORY_ENVIRONMENT = "EYVAN_CELL_STAGE_DIR"
STAGE_SOURCES_ENVIRONMENT = "EYVAN_CELL_STAGE_SOURCES"
CHUNK_BYTES = 1 << 20
_INTEGRITY_FRAGMENT = re.compile(r"^sha256[=:]([0-9a-f]{64})$")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class AssetStageVerdict(StrEnum):
    OK = "ok"
    REFUSED = "refused"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class AssetStageResult:
    verdict: AssetStageVerdict
    size_bytes: int = 0
    digest: str | None = None
    detail: str = ""
    path: str | None = None


@dataclass(frozen=True, slots=True)
class AssetReference:
    raw: str
    scheme: str
    location: str
    expected_digest: str | None = None


class AssetRefusedError(RuntimeError):
    """This source can never satisfy this request as written."""


class AssetTransferError(RuntimeError):
    """The transfer did not complete and nothing was established by it."""


@dataclass(frozen=True, slots=True)
class AssetStream:
    offset: int
    chunks: tp.Iterator[bytes]


class AssetSource(tp.Protocol):
    def size(self, reference: AssetReference) -> int: ...
    def stream(self, reference: AssetReference, *, offset: int) -> tp.ContextManager[AssetStream]: ...


class FileAssetSource:
    """Read regular files from a mounted filesystem without following symlinks."""

    def _path(self, reference: AssetReference) -> Path:
        path = Path(reference.location)
        if not path.is_absolute():
            raise AssetRefusedError(f"asset {reference.raw!r} must name an absolute path")
        walked = Path(path.anchor)
        for part in path.parts[1:]:
            walked = walked / part
            if walked.is_symlink():
                raise AssetRefusedError(
                    f"asset {reference.raw!r} is reached through the symbolic link {walked}; "
                    "only real files can be staged"
                )
        return path

    def size(self, reference: AssetReference) -> int:
        path = self._path(reference)
        try:
            st = path.stat()
        except FileNotFoundError as exc:
            raise AssetRefusedError(f"asset {reference.raw!r} does not exist on this host") from exc
        except OSError as exc:
            raise AssetTransferError(f"could not read asset {reference.raw!r}: {exc}") from exc
        if not path.is_file():
            raise AssetRefusedError(f"asset {reference.raw!r} is not a regular file; only files can be staged")
        return st.st_size

    @contextlib.contextmanager
    def stream(self, reference: AssetReference, *, offset: int) -> tp.Iterator[AssetStream]:
        path = self._path(reference)
        try:
            handle = path.open("rb")
            handle.seek(offset)
        except FileNotFoundError as exc:
            raise AssetRefusedError(f"asset {reference.raw!r} does not exist on this host") from exc
        except OSError as exc:
            raise AssetTransferError(f"could not open asset {reference.raw!r}: {exc}") from exc
        try:
            yield AssetStream(offset, iter(lambda: handle.read(CHUNK_BYTES), b""))
        finally:
            handle.close()


class HttpAssetSource:
    """Fetch bounded assets over HTTP with Content-Length enforcement and range resume."""

    def __init__(self, *, timeout_s: float = 300.0, client: tp.Any = None) -> None:
        self._timeout_s, self._client = timeout_s, client

    def _transport(self) -> tp.Any:
        if self._client is not None:
            return contextlib.nullcontext(self._client)
        import httpx

        return httpx.Client(timeout=self._timeout_s, follow_redirects=True)

    @staticmethod
    def _refuse(status_code: int, reference: AssetReference) -> None:
        if 400 <= status_code < 500:
            raise AssetRefusedError(f"asset {reference.raw!r} was rejected with HTTP {status_code}")
        raise AssetTransferError(f"asset {reference.raw!r} could not be read: HTTP {status_code}")

    def size(self, reference: AssetReference) -> int:
        import httpx

        try:
            with self._transport() as client:
                r = client.request("HEAD", reference.location)
        except httpx.HTTPError as exc:
            raise AssetTransferError(f"asset {reference.raw!r} could not be reached: {exc}") from exc
        if r.status_code >= 400:
            self._refuse(r.status_code, reference)
        declared = r.headers.get("content-length")
        if declared is None or not declared.strip().isdigit():
            raise AssetRefusedError(
                f"asset {reference.raw!r} declares no content length, so the fetch cannot be bounded"
            )
        return int(declared.strip())

    @contextlib.contextmanager
    def stream(self, reference: AssetReference, *, offset: int) -> tp.Iterator[AssetStream]:
        import httpx

        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        try:
            with self._transport() as client, client.stream("GET", reference.location, headers=headers) as r:
                if r.status_code >= 400:
                    self._refuse(r.status_code, reference)
                yield AssetStream(offset if r.status_code == 206 else 0, r.iter_bytes(CHUNK_BYTES))
        except httpx.HTTPError as exc:
            raise AssetTransferError(f"asset {reference.raw!r} transfer failed: {exc}") from exc


def parse_asset_reference(asset: str) -> AssetReference:
    """Parse one named asset into a scheme, location, and optional SHA-256 digest."""
    if not isinstance(asset, str) or not asset.strip() or asset != asset.strip():
        raise ValueError("a named asset must be a non-empty trimmed string")
    if "\x00" in asset:
        raise ValueError("a named asset must not contain NUL bytes")
    location, _, fragment = asset.rpartition("#")
    integrity = _INTEGRITY_FRAGMENT.fullmatch(fragment) if location else None
    expected = f"sha256:{integrity.group(1)}" if integrity is not None else None
    if integrity is None:
        location = asset
    split = urlsplit(location)
    scheme = split.scheme.lower()
    if scheme in {"", "file"}:
        return AssetReference(asset, "file", unquote(split.path) if scheme == "file" else location, expected)
    return AssetReference(asset, scheme, location, expected)


def default_asset_sources() -> dict[str, AssetSource]:
    return {"file": FileAssetSource(), "http": HttpAssetSource(), "https": HttpAssetSource()}


def stage_sources_from_environment(value: str | None = None) -> tuple[str, ...]:
    raw = os.getenv(STAGE_SOURCES_ENVIRONMENT, "") if value is None else value
    return tuple(sorted({item for item in re.split(r"[\s,]+", raw) if item}))


def _digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _asset_key(asset: str) -> str:
    fp = hashlib.sha256(asset.encode("utf-8")).hexdigest()[:32]
    tail = _SAFE_NAME.sub("-", PurePosixPath(asset.split("#", 1)[0]).name)[-48:].strip("-")
    return f"{fp}-{tail}" if tail else fp


def _cell_directory(cell_id: str) -> str:
    if not isinstance(cell_id, str) or not cell_id.strip() or cell_id != cell_id.strip():
        raise ValueError("a cell ID must be a non-empty trimmed string")
    if "\x00" in cell_id or "/" in cell_id or "\\" in cell_id or cell_id in {".", ".."}:
        raise ValueError("a cell ID must not contain path separators")
    return cell_id


@dataclass(frozen=True, slots=True)
class _AssetPaths:
    published: Path
    partial: Path
    quarantined: Path


@tp.runtime_checkable
class AssetStageDriver(tp.Protocol):
    def measure(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult: ...
    def stage(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult: ...
    def evict(self, cell_id: str, asset: str) -> AssetStageResult: ...


@dataclass(slots=True)
class LocalAssetStageExecutor:
    """Materialize, measure, verify, quarantine, and evict named assets on local disk."""

    root: Path
    allowed_prefixes: tuple[str, ...] = ()
    sources: dict[str, AssetSource] = field(default_factory=default_asset_sources)

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser()
        if not self.root.is_absolute():
            raise ValueError("a cell stage root must be an absolute path")
        self.allowed_prefixes = tuple(sorted({item for item in self.allowed_prefixes if item}))

    @classmethod
    def from_environment(cls, default_root: str | os.PathLike[str]) -> LocalAssetStageExecutor:
        return cls(
            root=Path(os.getenv(STAGE_DIRECTORY_ENVIRONMENT) or str(default_root)).expanduser().resolve(),
            allowed_prefixes=stage_sources_from_environment(),
        )

    def _paths(self, cell_id: str, asset: str) -> _AssetPaths:
        root, key = self.root / _cell_directory(cell_id), _asset_key(asset)
        return _AssetPaths(root / "assets" / key, root / "partial" / f"{key}.part", root / "quarantine" / key)

    def _reference(self, asset: str) -> AssetReference:
        ref = parse_asset_reference(asset)
        if not any(asset == p or asset.startswith(p if p.endswith("/") else f"{p}/") for p in self.allowed_prefixes):
            raise AssetRefusedError(
                f"asset {asset!r} matches no declared stage source on this host; "
                f"set {STAGE_SOURCES_ENVIRONMENT} to the prefixes this fleet may fetch"
            )
        if ".." in PurePosixPath(ref.location).parts:
            raise AssetRefusedError(f"asset {asset!r} must not traverse out of its declared source")
        if ref.scheme not in self.sources:
            raise AssetRefusedError(f"this host cannot fetch {ref.scheme}:// assets")
        return ref

    def _run_guarded(
        self, cell_id: str, asset: str, fn: tp.Callable[[AssetReference, _AssetPaths], AssetStageResult]
    ) -> AssetStageResult:
        try:
            return fn(self._reference(asset), self._paths(cell_id, asset))
        except (AssetRefusedError, ValueError) as exc:
            return AssetStageResult(AssetStageVerdict.REFUSED, detail=str(exc))
        except (AssetTransferError, OSError) as exc:
            return AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=str(exc))

    def measure(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        def op(ref: AssetReference, paths: _AssetPaths) -> AssetStageResult:
            if paths.published.is_file():
                return AssetStageResult(
                    AssetStageVerdict.OK,
                    paths.published.stat().st_size,
                    detail=f"already staged on this host; this cell may admit {max_bytes} bytes",
                    path=str(paths.published),
                )
            declared = self.sources[ref.scheme].size(ref)
            return AssetStageResult(
                AssetStageVerdict.OK,
                declared,
                detail=f"the source declares {declared} bytes; this cell may admit {max_bytes}",
            )

        return self._run_guarded(cell_id, asset, op)

    def stage(self, cell_id: str, asset: str, *, max_bytes: int) -> AssetStageResult:
        return self._run_guarded(
            cell_id,
            asset,
            lambda ref, paths: (
                self._verify(ref, paths, max_bytes=max_bytes, detail="already staged on this host")
                if paths.published.is_file()
                else self._fetch(ref, paths, max_bytes=max_bytes)
            ),
        )

    def evict(self, cell_id: str, asset: str) -> AssetStageResult:
        try:
            paths = self._paths(cell_id, asset)
        except ValueError as exc:
            return AssetStageResult(AssetStageVerdict.REFUSED, detail=str(exc))
        freed = 0
        try:
            for path in (paths.published, paths.partial, paths.quarantined):
                if path.exists():
                    freed += path.stat().st_size
                    path.unlink()
        except OSError as exc:
            return AssetStageResult(AssetStageVerdict.INCONCLUSIVE, detail=f"could not remove {asset!r}: {exc}")
        return AssetStageResult(AssetStageVerdict.OK, freed, detail=f"removed {freed} bytes")

    def _check_digest(
        self, ref: AssetReference, source: Path, paths: _AssetPaths
    ) -> tuple[str | None, AssetStageResult | None]:
        digest = _digest_file(source)
        if ref.expected_digest is not None and digest != ref.expected_digest:
            return None, self._quarantine(ref, source, paths, digest)
        return digest, None

    def _verify(self, ref: AssetReference, paths: _AssetPaths, *, max_bytes: int, detail: str) -> AssetStageResult:
        observed = paths.published.stat().st_size
        if observed > max_bytes:
            return AssetStageResult(
                AssetStageVerdict.REFUSED, detail=f"asset holds {observed} bytes; this cell may admit {max_bytes}"
            )
        digest, err = self._check_digest(ref, paths.published, paths)
        return err or AssetStageResult(AssetStageVerdict.OK, observed, digest, detail, str(paths.published))

    def _fetch(self, ref: AssetReference, paths: _AssetPaths, *, max_bytes: int) -> AssetStageResult:
        declared = self.sources[ref.scheme].size(ref)
        if declared > max_bytes:
            return AssetStageResult(
                AssetStageVerdict.REFUSED, detail=f"asset needs {declared} bytes; this cell may admit {max_bytes}"
            )
        create_private_directory(paths.partial.parent)
        create_private_directory(paths.published.parent)
        resume = paths.partial.stat().st_size if paths.partial.is_file() else 0
        resume = 0 if resume > declared else resume
        written = (
            declared
            if resume == declared and declared
            else self._transfer(ref, paths.partial, offset=resume, max_bytes=max_bytes)
        )
        if written > max_bytes:
            paths.partial.unlink(missing_ok=True)
            return AssetStageResult(
                AssetStageVerdict.REFUSED, detail=f"asset exceeded the {max_bytes} byte bound it was admitted under"
            )
        if written != declared:
            return AssetStageResult(
                AssetStageVerdict.INCONCLUSIVE,
                detail=f"transferred {written} of {declared} bytes; the partial copy is resumable",
            )
        digest, err = self._check_digest(ref, paths.partial, paths)
        if err is not None:
            return err
        os.replace(paths.partial, paths.published)
        return AssetStageResult(AssetStageVerdict.OK, written, digest, "staged", str(paths.published))

    def _transfer(self, ref: AssetReference, partial: Path, *, offset: int, max_bytes: int) -> int:
        with self.sources[ref.scheme].stream(ref, offset=offset) as stream:
            if stream.offset and not partial.is_file():
                raise AssetTransferError("the source resumed a transfer this host holds no partial copy of")
            written = stream.offset
            with partial.open("r+b" if stream.offset else "wb") as handle:
                handle.seek(stream.offset)
                handle.truncate(stream.offset)
                try:
                    for chunk in stream.chunks:
                        handle.write(chunk)
                        written += len(chunk)
                        if written > max_bytes:
                            break
                finally:
                    handle.flush()
                    os.fsync(handle.fileno())
        return written

    def _quarantine(self, ref: AssetReference, source: Path, paths: _AssetPaths, digest: str) -> AssetStageResult:
        create_private_directory(paths.quarantined.parent)
        os.replace(source, paths.quarantined)
        logger.warning(
            "quarantined asset %s: declared %s, observed %s; kept at %s",
            ref.raw,
            ref.expected_digest,
            digest,
            paths.quarantined,
        )
        return AssetStageResult(
            AssetStageVerdict.REFUSED,
            detail=(
                f"asset declared {ref.expected_digest} and observed {digest}; "
                f"the bytes were quarantined at {paths.quarantined} and not served"
            ),
        )


__all__ = (
    "CHUNK_BYTES",
    "STAGE_DIRECTORY_ENVIRONMENT",
    "STAGE_SOURCES_ENVIRONMENT",
    "AssetReference",
    "AssetRefusedError",
    "AssetSource",
    "AssetStageDriver",
    "AssetStageResult",
    "AssetStageVerdict",
    "AssetStream",
    "AssetTransferError",
    "FileAssetSource",
    "HttpAssetSource",
    "LocalAssetStageExecutor",
    "default_asset_sources",
    "parse_asset_reference",
    "stage_sources_from_environment",
)
