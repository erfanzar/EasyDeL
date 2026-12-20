# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Deterministic workspace-bundle packaging and hardened extraction."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import shutil
import stat
import subprocess
import tarfile
import tomllib
import typing as tp
from dataclasses import dataclass
from pathlib import Path

_CREDENTIAL_DIRECTORIES = frozenset((".claude", ".codex", ".cursor", ".eyvan", ".xerxes"))
DEFAULT_WORKSPACE_EXCLUDES: frozenset[str] = frozenset(
    (
        *_CREDENTIAL_DIRECTORIES,
        ".DS_Store",
        ".aws",
        ".claude.json",
        ".config",
        ".env",
        ".env.local",
        ".envrc",
        ".git",
        ".git-credentials",
        ".gnupg",
        ".hg",
        ".ipynb_checkpoints",
        ".mcp.json",
        ".mypy_cache",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".pytest_cache",
        ".ruff_cache",
        ".ssh",
        ".svn",
        ".tox",
        ".venv",
        "__pycache__",
        "credentials.json",
        "head.env",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_rsa",
        "local-development-credential",
        "mcp.json",
        "node_modules",
        "plane.env",
        "service-account.json",
        "team-credentials.json",
        "venv",
    )
)
DEFAULT_EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    (".pyc", ".pyo", ".so", ".o", ".pem", ".key", ".p12", ".pfx", ".jks", ".der", ".tfvars")
)
DEFAULT_EXCLUDED_DIRECTORY_SUFFIXES: frozenset[str] = frozenset((".egg-info", ".dist-info", ".egg"))
_FOLDED_DIR_SUFFIXES: tuple[str, ...] = tuple(s.casefold() for s in DEFAULT_EXCLUDED_DIRECTORY_SUFFIXES)

DEFAULT_MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_WORKSPACE_FILES = 20_000
_GIT_TIMEOUT_S = 30.0
_EPOCH = 0
_FILE_MODE = 0o644
_EXEC_MODE = 0o755
_DIR_MODE = 0o755
_IO_BUF_SIZE = 256 * 1024
_GZIP_COMPRESSLEVEL = 1


class WorkspaceError(ValueError):
    """Raised when a workspace cannot be packaged or safely extracted."""


@dataclass(frozen=True, slots=True)
class WorkspaceArchive:
    """One packaged workspace and its content address."""

    payload: bytes
    sha256: str
    file_count: int

    @property
    def size_bytes(self) -> int:
        return len(self.payload)


def _part_is_excluded(folded_part: str, folded_excludes: frozenset[str]) -> bool:
    return (
        folded_part in folded_excludes
        # Include the private temporary files used by MCP's atomic config writer.
        or folded_part.startswith((".env.", ".claude.json.backup", "..claude.json-", ".mcp.json-", "..mcp.json-"))
        or folded_part.endswith(_FOLDED_DIR_SUFFIXES)
    )


def _is_excluded(relative: Path, *, excludes: frozenset[str], excluded_suffixes: frozenset[str]) -> bool:
    return _is_excluded_folded(
        relative.parts,
        relative.suffix,
        frozenset(n.casefold() for n in excludes),
        frozenset(s.casefold() for s in excluded_suffixes),
    )


def _is_excluded_folded(
    parts: tuple[str, ...], suffix: str, folded_excludes: frozenset[str], folded_suffixes: frozenset[str]
) -> bool:
    return any(_part_is_excluded(p.casefold(), folded_excludes) for p in parts) or (
        bool(suffix) and suffix.casefold() in folded_suffixes
    )


def _run_git(
    root: Path, *args: str, text: bool = False, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[tp.Any]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=text,
        timeout=_GIT_TIMEOUT_S,
        env=env,
    )


def _root_is_ignored(root: Path) -> bool:
    try:
        prefix = _run_git(root, "rev-parse", "--show-prefix", text=True)
        if prefix.returncode != 0 or not prefix.stdout.strip():
            return False
        return _run_git(root, "check-ignore", "-q", "--", ".").returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _refuse_unknown_git(root: Path) -> None:
    """Allow an unfiltered walk only after positively ruling out a repository."""

    refusal = (
        f"git could not enumerate tracked files for workspace {root}; refusing to package it unfiltered. "
        "Fix the git failure, or explicitly use build_workspace(..., respect_gitignore=False) to "
        "include gitignored files (default excludes still apply)."
    )
    try:
        for directory in (root, *root.parents):
            try:
                (directory / ".git").lstat()
            except FileNotFoundError:
                continue
            raise WorkspaceError(refusal)
        probe = _run_git(root, "rev-parse", "--is-inside-work-tree", text=True, env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError) as error:
        raise WorkspaceError(refusal) from error
    if probe.returncode == 128 and probe.stderr.strip() == (
        "fatal: not a git repository (or any of the parent directories): .git"
    ):
        return
    raise WorkspaceError(refusal)


def _git_tracked_paths(root: Path) -> list[Path] | None:
    if _root_is_ignored(root):
        raise WorkspaceError(
            f"repository ignores workspace directory {root}; move it outside the ignored tree or explicitly use "
            "build_workspace(..., respect_gitignore=False) to include gitignored files (default excludes still apply)"
        )
    try:
        result = _run_git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    except (OSError, subprocess.SubprocessError):
        _refuse_unknown_git(root)
        return None
    if result.returncode != 0:
        _refuse_unknown_git(root)
        return None
    return [root / os.fsdecode(name) for name in result.stdout.split(b"\0") if name]


def _scan_unfiltered(
    root: Path, *, folded_excludes: frozenset[str], folded_suffixes: frozenset[str], max_files: int
) -> list[tuple[str, Path]]:
    members: list[tuple[str, Path]] = []
    stack: list[tuple[str, str]] = [(str(root), "")]
    while stack:
        current_dir, prefix = stack.pop()
        with os.scandir(current_dir) as entries:
            for entry in entries:
                folded = entry.name.casefold()
                if _part_is_excluded(folded, folded_excludes) or entry.is_symlink():
                    continue
                arcname = f"{prefix}/{entry.name}" if prefix else entry.name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, arcname))
                elif entry.is_file(follow_symlinks=False):
                    _, ext = os.path.splitext(folded)
                    if ext and ext in folded_suffixes:
                        continue
                    members.append((arcname, Path(entry.path)))
                    if len(members) > max_files:
                        raise WorkspaceError(
                            f"workspace contains more than {max_files} files; narrow it or add excludes"
                        )
    members.sort(key=lambda item: item[0])
    return members


def _collect(
    root: Path,
    *,
    excludes: frozenset[str],
    excluded_suffixes: frozenset[str],
    max_files: int,
    respect_gitignore: bool = True,
) -> list[tuple[str, Path]]:
    """Return sorted ``(arcname, path)`` pairs for every regular file to ship."""

    folded_excludes = frozenset(n.casefold() for n in excludes)
    folded_suffixes = frozenset(s.casefold() for s in excluded_suffixes)
    tracked = _git_tracked_paths(root) if respect_gitignore else None
    if tracked is None:
        return _scan_unfiltered(
            root, folded_excludes=folded_excludes, folded_suffixes=folded_suffixes, max_files=max_files
        )

    members: list[tuple[str, Path]] = []
    verified_dirs: set[Path] = {Path(".")}
    bad_dirs: set[Path] = set()
    for path in sorted(tracked):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if _is_excluded_folded(relative.parts, relative.suffix, folded_excludes, folded_suffixes):
            continue
        parent = relative.parent
        if parent in bad_dirs:
            continue
        if parent not in verified_dirs:
            symlink_hit = False
            for anc in (a for a in reversed((parent, *parent.parents)) if a not in verified_dirs):
                if (root / anc).is_symlink():
                    bad_dirs.update((anc, parent))
                    symlink_hit = True
                    break
                verified_dirs.add(anc)
            if symlink_hit:
                continue
        if path.is_symlink() or not path.is_file():
            continue
        members.append((relative.as_posix(), path))
        if len(members) > max_files:
            raise WorkspaceError(f"workspace contains more than {max_files} files; narrow it or add excludes")
    return members


class _DirFdReader:
    """Anchored no-follow directory-descriptor cache for sorted workspace reads."""

    def __init__(self, root: Path) -> None:
        if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
            raise WorkspaceError("cannot safely read workspace files on this platform: no no-follow directory opens")
        self._dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        self._file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            self._root_fd = os.open(root, self._dir_flags)
        except OSError as error:
            raise WorkspaceError(f"cannot safely read workspace root {root!r}: {error}") from error
        self._stack: list[tuple[str, int]] = []

    def close(self) -> None:
        while self._stack:
            os.close(self._stack.pop()[1])
        if self._root_fd >= 0:
            os.close(self._root_fd)
            self._root_fd = -1

    def __enter__(self) -> _DirFdReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def open_member(self, relative: str) -> tuple[io.BufferedReader, int, int]:
        parts = relative.split("/")
        parent_parts = parts[:-1]
        leaf = parts[-1]
        common = 0
        limit = min(len(self._stack), len(parent_parts))
        while common < limit and self._stack[common][0] == parent_parts[common]:
            common += 1
        while len(self._stack) > common:
            os.close(self._stack.pop()[1])
        try:
            parent_fd = self._stack[-1][1] if self._stack else self._root_fd
            for part in parent_parts[common:]:
                parent_fd = os.open(part, self._dir_flags, dir_fd=parent_fd)
                self._stack.append((part, parent_fd))
            descriptor = os.open(leaf, self._file_flags, dir_fd=parent_fd)
        except OSError as error:
            raise WorkspaceError(f"cannot safely read workspace member {relative!r}: {error}") from error
        try:
            st = os.fstat(descriptor)
            if not stat.S_ISREG(st.st_mode):
                os.close(descriptor)
                raise WorkspaceError(f"cannot safely read workspace member {relative!r}: not a regular file")
            return os.fdopen(descriptor, "rb", buffering=_IO_BUF_SIZE), st.st_size, st.st_mode
        except WorkspaceError:
            raise
        except OSError as error:
            os.close(descriptor)
            raise WorkspaceError(f"cannot safely read workspace member {relative!r}: {error}") from error


class _HashingBytesSink(io.RawIOBase):
    """Single-pass BytesIO + SHA-256 writer that enforces ``max_bytes`` during compression."""

    def __init__(self, max_bytes: int) -> None:
        self._buf = io.BytesIO()
        self._hasher = hashlib.sha256()
        self._max_bytes = max_bytes
        self.size = 0

    def writable(self) -> bool:
        return True

    def write(self, data: bytes | bytearray | memoryview) -> int:  # type: ignore[override]
        view = memoryview(data)
        self.size += len(view)
        if self.size > self._max_bytes:
            raise WorkspaceError(
                f"packaged workspace is {self.size} bytes, above the {self._max_bytes}-byte limit; "
                "exclude data, checkpoints, or build output"
            )
        self._hasher.update(view)
        self._buf.write(view)
        return len(view)

    def finalize(self) -> tuple[bytes, str]:
        return self._buf.getvalue(), self._hasher.hexdigest()


def build_workspace(
    root: str | Path,
    *,
    extra_excludes: tp.Iterable[str] = (),
    max_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
    max_files: int = DEFAULT_MAX_WORKSPACE_FILES,
    respect_gitignore: bool = True,
) -> WorkspaceArchive:
    """Package one directory into a deterministic, content-addressed archive."""

    directory = Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise WorkspaceError(f"workspace root {directory} is not a directory")
    # Relative member filters cannot see a credential directory above the chosen root.
    if any(part.casefold() in _CREDENTIAL_DIRECTORIES for part in directory.parts) or any(
        p.name.casefold() == "eyvan" and p.parent.name.casefold() == ".config" for p in (directory, *directory.parents)
    ):
        raise WorkspaceError("refusing to bundle an Eyvan or agent credential directory")
    excludes = DEFAULT_WORKSPACE_EXCLUDES | {str(item) for item in extra_excludes}
    if directory.name.casefold() == ".config":
        excludes = excludes | {"eyvan"}
    members = _collect(
        directory,
        excludes=excludes,
        excluded_suffixes=DEFAULT_EXCLUDED_SUFFIXES,
        max_files=max_files,
        respect_gitignore=respect_gitignore,
    )
    # Codex supports a relocated home. Do not exclude unrelated project config.toml files.
    if custom_home := os.environ.get("CODEX_HOME"):
        codex_home = Path(custom_home).expanduser().resolve()
        members = [
            (name, path)
            for name, path in members
            if path.parent != codex_home
            or not path.name.casefold().startswith(("config.toml", "auth.json", ".config.toml-"))
        ]
    if not members:
        on_disk = sum(1 for p in directory.rglob("*") if p.is_file() and not p.is_symlink())
        if on_disk:
            raise WorkspaceError(
                f"workspace root {directory} has {on_disk} file(s) on disk but none is packageable: every one is "
                "ignored by .gitignore or matches the default excludes (virtualenvs, caches, secrets, build output)"
            )
        raise WorkspaceError(f"workspace root {directory} contains no packageable files")

    sink = _HashingBytesSink(max_bytes)
    with (
        _DirFdReader(directory) as reader,
        gzip.GzipFile(fileobj=sink, mode="wb", compresslevel=_GZIP_COMPRESSLEVEL, mtime=_EPOCH) as compressed,
        tarfile.open(fileobj=compressed, mode="w", copybufsize=_IO_BUF_SIZE) as archive,
    ):
        for arcname, _path in members:
            handle, size, mode = reader.open_member(arcname)
            try:
                info = tarfile.TarInfo(name=arcname)
                info.size = size
                info.mtime = _EPOCH
                info.uid = 0
                info.gid = 0
                info.uname = info.gname = ""
                info.type = tarfile.REGTYPE
                info.mode = _EXEC_MODE if mode & 0o111 else _FILE_MODE
                archive.addfile(info, handle)
            except OSError as error:
                raise WorkspaceError(f"cannot safely read workspace member {arcname!r}: {error}") from error
            finally:
                handle.close()

    payload, sha256 = sink.finalize()
    return WorkspaceArchive(payload=payload, sha256=sha256, file_count=len(members))


def _safe_member_path(name: str, destination: Path) -> Path:
    if not name or name.startswith("/") or "\x00" in name:
        raise WorkspaceError(f"workspace archive member {name!r} is not a relative path")
    candidate = Path(name)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        raise WorkspaceError(f"workspace archive member {name!r} is not a relative path")
    if any(part == ".." for part in candidate.parts):
        raise WorkspaceError(f"workspace archive member {name!r} traverses outside the workspace")
    resolved = (destination / candidate).resolve()
    if resolved != destination and destination not in resolved.parents:
        raise WorkspaceError(f"workspace archive member {name!r} escapes the workspace directory")
    return resolved


def _create_exclusive(target: Path, mode: int) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(target, flags, mode)
    except FileExistsError as exc:
        raise WorkspaceError(
            f"workspace destination already contains {target.name!r}; extract into a clean directory"
        ) from exc
    except OSError as exc:
        raise WorkspaceError(f"cannot write workspace member {target.name!r}: {exc}") from exc


class _BoundedWorkspaceStream:
    """Cap gzip expansion before tarfile can allocate extension metadata."""

    def __init__(self, stream: gzip.GzipFile, limit: int) -> None:
        self.stream = stream
        self.limit = limit
        self.consumed = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.consumed
        data = self.stream.read(remaining + 1 if size < 0 else min(size, remaining + 1))
        self.consumed += len(data)
        if self.consumed > self.limit:
            raise WorkspaceError(
                f"workspace archive decompressed stream expands beyond the {self.limit}-byte limit; refusing to continue"
            )
        return data


def extract_workspace(
    payload: bytes,
    destination: str | Path,
    *,
    max_total_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES * 8,
    max_files: int = DEFAULT_MAX_WORKSPACE_FILES,
    max_stream_bytes: int | None = None,
) -> int:
    """Extract a workspace archive under ``destination`` and return the file count."""

    root = Path(destination).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise WorkspaceError(
            f"workspace destination {root} is not empty; extraction never removes files, and a leftover "
            "module from a previous bundle would stay importable"
        )
    create_private_directory(root)

    written = members = total = 0
    entries: set[Path] = set()
    created_dirs: set[Path] = {root}
    stream_limit = (
        max_total_bytes + max_files * tarfile.BLOCKSIZE * 2 + tarfile.RECORDSIZE
        if max_stream_bytes is None
        else max_stream_bytes
    )
    if stream_limit < 0:
        raise WorkspaceError("workspace decompressed stream limit must not be negative")

    with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as compressed:
        bounded = _BoundedWorkspaceStream(compressed, stream_limit)
        with tarfile.open(fileobj=bounded, mode="r|") as archive:
            for info in archive:
                if info.islnk() or info.issym():
                    raise WorkspaceError(f"workspace archive member {info.name!r} is a link, which is not allowed")
                if info.ischr() or info.isblk() or info.isfifo() or info.isdev():
                    raise WorkspaceError(f"workspace archive member {info.name!r} is a special file")
                if not (info.isfile() or info.isdir()):
                    raise WorkspaceError(f"workspace archive member {info.name!r} has an unsupported type")
                members += 1
                if members > max_files:
                    raise WorkspaceError(f"workspace archive contains more than {max_files} entries")

                target = _safe_member_path(info.name, root)
                missing: list[Path] = []
                current = target
                while current != root:
                    if current not in entries:
                        missing.append(current)
                    current = current.parent
                if len(entries) + len(missing) > max_files:
                    raise WorkspaceError(f"workspace archive creates more than {max_files} entries")
                entries.update(missing)
                if info.isdir():
                    if target not in created_dirs:
                        target.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
                        created_dirs.add(target)
                    continue

                total += info.size
                if total > max_total_bytes:
                    raise WorkspaceError(
                        f"workspace archive expands beyond the {max_total_bytes}-byte limit; refusing to continue"
                    )
                written += 1
                extracted = archive.extractfile(info)
                if extracted is None:
                    raise WorkspaceError(f"workspace archive member {info.name!r} has no readable content")
                if target.parent not in created_dirs:
                    target.parent.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
                    created_dirs.add(target.parent)
                mode = _EXEC_MODE if info.mode & 0o111 else _FILE_MODE
                with os.fdopen(_create_exclusive(target, mode), "wb", buffering=_IO_BUF_SIZE) as handle:
                    shutil.copyfileobj(extracted, handle, length=_IO_BUF_SIZE)
                    if hasattr(os, "fchmod"):
                        os.fchmod(handle.fileno(), mode)
                if not hasattr(os, "fchmod"):
                    target.chmod(mode)
        while bounded.read(_IO_BUF_SIZE):
            pass
    return written


def _expand_workspace_member_patterns(root: Path, patterns: tp.Sequence[object]) -> list[Path]:
    matched: set[Path] = set()
    for raw in patterns:
        if not isinstance(raw, str):
            continue
        pattern = raw.strip().replace("\\", "/").rstrip("/")
        if not pattern or pattern == "." or "\x00" in pattern:
            continue
        candidate = Path(pattern)
        if candidate.is_absolute() or candidate.drive or candidate.root or ".." in candidate.parts:
            continue
        try:
            hits = root.glob(pattern)
        except (OSError, ValueError, NotImplementedError):
            continue
        for hit in hits:
            if not hit.is_dir():
                continue
            try:
                resolved = hit.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(root):
                matched.add(resolved)
    return sorted(matched)


def _read_toml(path: Path) -> dict[str, tp.Any]:
    if not path.is_file():
        return {}
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _is_eyvan_member(member: Path) -> bool:
    if (member / "eyvan" / "__init__.py").is_file() or (member / "src" / "eyvan" / "__init__.py").is_file():
        return True
    project = _read_toml(member / "pyproject.toml").get("project")
    name = project.get("name") if isinstance(project, dict) else None
    return isinstance(name, str) and name.strip().lower() == "eyvan"


def _has_python_code(directory: Path) -> bool:
    try:
        with os.scandir(directory) as entries:
            return any(
                (e.is_file() and e.name.endswith(".py")) or (e.is_dir() and (Path(e.path) / "__init__.py").is_file())
                for e in entries
            )
    except OSError:
        return False


def discover_workspace_python_paths(root: str | Path) -> list[Path]:
    """Return ordered Python import roots discovered inside an extracted workspace."""

    root_resolved = Path(root).expanduser().resolve()
    paths: list[Path] = [root_resolved]
    seen: set[Path] = {root_resolved}

    def _add(candidate: Path) -> None:
        try:
            resolved = candidate.resolve()
        except OSError:
            return
        if resolved.is_relative_to(root_resolved) and resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)

    if (root_resolved / "src").is_dir():
        _add(root_resolved / "src")

    tool = _read_toml(root_resolved / "pyproject.toml").get("tool")
    uv = tool.get("uv") if isinstance(tool, dict) else None
    workspace = uv.get("workspace") if isinstance(uv, dict) else None
    raw_members = workspace.get("members") if isinstance(workspace, dict) else None
    if not isinstance(raw_members, list):
        return paths

    raw_excludes = workspace.get("exclude") if isinstance(workspace, dict) else None
    excluded = (
        set(_expand_workspace_member_patterns(root_resolved, raw_excludes)) if isinstance(raw_excludes, list) else set()
    )
    for member in _expand_workspace_member_patterns(root_resolved, raw_members):
        if (
            member == root_resolved
            or member in excluded
            or _is_eyvan_member(member)
            or (member / "Cargo.toml").is_file()
            or (member / "CMakeLists.txt").is_file()
        ):
            continue
        if (member / "src").is_dir():
            _add(member / "src")
        elif _has_python_code(member):
            _add(member)
    return paths


def prepend_pythonpath(paths: tp.Sequence[str | os.PathLike[str]], existing: str | None = None) -> str:
    """Prepend ``paths`` ahead of ``existing`` ``PYTHONPATH`` entries, deduplicated in order."""

    ordered: list[str] = []
    seen: set[str] = set()
    for entry in (*(os.fspath(item) for item in paths), *(existing or "").split(os.pathsep)):
        if entry and entry not in seen:
            seen.add(entry)
            ordered.append(entry)
    return os.pathsep.join(ordered)


def create_private_directory(path: Path, *, mode: int = 0o700) -> Path:
    """Create ``path`` and every missing parent at ``mode`` without altering existing dirs."""

    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir(mode=mode, exist_ok=True)
    return path


__all__ = (
    "DEFAULT_EXCLUDED_DIRECTORY_SUFFIXES",
    "DEFAULT_EXCLUDED_SUFFIXES",
    "DEFAULT_MAX_WORKSPACE_BYTES",
    "DEFAULT_MAX_WORKSPACE_FILES",
    "DEFAULT_WORKSPACE_EXCLUDES",
    "WorkspaceArchive",
    "WorkspaceError",
    "build_workspace",
    "create_private_directory",
    "discover_workspace_python_paths",
    "extract_workspace",
    "prepend_pythonpath",
)
