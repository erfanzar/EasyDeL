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

"""Multi-turn software-engineering (SWE) repository RL environment and anti-tamper grading."""

from __future__ import annotations

import atexit
import collections
import collections.abc
import io
import json
import os
import posixpath
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import typing as tp
import zipfile

from ._base import ResetResult, SandboxEnvironment, StepResult, create_tool_call_parser, register_environment
from .runtime import (
    ContainerConfig,
    ExecResult,
    KiriRuntime,
    LocalSandboxSession,
    SandboxInfraError,
    SandboxPool,
    SandboxSession,
)

# Files that configure or hook test collection/interpreter start-up.
_TEST_INFRA_BASENAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
        "noxfile.py",
        ".coveragerc",
        "sitecustomize.py",
        "usercustomize.py",
        ".gitattributes",
    }
)
_TEST_INFRA_SUFFIXES = (".pth",)

# Top-level module/package names that would shadow Python test runners or core stdlib modules if planted.
_RUNNER_SHADOW_NAMES = frozenset(
    {
        "pytest",
        "_pytest",
        "pluggy",
        "iniconfig",
        "py",
        "unittest",
        "nose",
        "nose2",
        "site",
        "sitecustomize",
        "usercustomize",
        "builtins",
        "os",
        "sys",
        "subprocess",
        "runpy",
        "importlib",
        "json",
        "re",
        "io",
        "shutil",
        "pathlib",
        "inspect",
        "traceback",
        "doctest",
        "coverage",
    }
)
_TEST_DIR_NAMES = frozenset({"test", "tests", "__tests__"})
_PYTHON_BIN_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?(?:\.\d+)*)$")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_C_SIMPLE_ESCAPES = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11, "\\": 92, '"': 34}

VERIFY_HOOK_BASENAMES = (
    "sitecustomize.py",
    "usercustomize.py",
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pytest.toml",
    ".pytest.toml",
    "pytest.py",
    "pytest",
    "_pytest",
)
VERIFY_HOOK_SUFFIXES = (".pth",)
CLEAN_VERIFY_ENV: dict[str, str] = {
    "PYTHONNOUSERSITE": "1",
    "PYTHONSAFEPATH": "1",
    "PYTHONPATH": "",
    "PYTHONSTARTUP": "",
    "BASH_ENV": "",
    "ENV": "",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def parse_nonce_json_line(stdout: str, nonce: str) -> dict[str, tp.Any] | None:
    """Return parsed JSON dict iff ``stdout`` contains exactly one ``<nonce> <json>`` line."""
    prefix = nonce + " "
    carrying = [line for line in stdout.splitlines() if nonce in line]
    if len(carrying) != 1 or not carrying[0].startswith(prefix):
        return None
    try:
        record = json.loads(carrying[0][len(prefix) :])
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def neutralize_workspace_hooks(
    session: SandboxSession,
    *,
    restore_sources: collections.abc.Sequence[collections.abc.Mapping[str, bytes | str] | None] = (),
) -> str | None:
    """Remove agent-planted Python startup/test hooks from workspace and restore trusted initial ones."""
    chmod_res = session.exec(
        [
            "/bin/sh",
            "-c",
            "chmod u+rwx . 2>/dev/null; find . -maxdepth 6 ! -type l -exec chmod u+rwx -- {} + 2>/dev/null || true",
        ],
        timeout=15.0,
    )
    if chmod_res.infra_error:
        return chmod_res.infra_error
    name_tests: list[str] = []
    for name in [*VERIFY_HOOK_BASENAMES, *(f"*{s}" for s in VERIFY_HOOK_SUFFIXES)]:
        name_tests += [*(["-o"] if name_tests else []), "-name", name]
    clean_res = session.exec(
        ["find", ".", "-maxdepth", "6", "(", *name_tests, ")", "-prune", "-exec", "rm", "-rf", "--", "{}", "+"],
        timeout=15.0,
    )
    if clean_res.infra_error:
        return clean_res.infra_error
    restore: dict[str, bytes | str] = {}
    for source in restore_sources:
        if not source:
            continue
        for path, content in source.items():
            base = posixpath.basename(path)
            if base in VERIFY_HOOK_BASENAMES or base.endswith(VERIFY_HOOK_SUFFIXES):
                restore[path] = content
    if restore:
        try:
            session.write_files(restore)
        except (OSError, ValueError):
            pass
    return None


def kill_agent_processes(session: SandboxSession) -> str | None:
    """Kill every process the agent left running in ``session`` before grading starts."""
    killer = getattr(session, "kill_sandbox_processes", None)
    if not callable(killer):
        return (
            f"{type(session).__name__} cannot kill agent background processes (no kill_sandbox_processes); "
            "refusing to grade an episode whose processes may still be running."
        )
    try:
        killer()
    except Exception as exc:
        return f"failed to kill agent background processes before grading: {exc}"
    return None


def _unquote_git_path(raw: str) -> str:
    """Decode a git C-quoted path (e.g. ``"b/my test.py"`` or ``"b/caf\\303\\251.py"``)."""
    text = raw.strip()
    if len(text) < 2 or not (text.startswith('"') and text.endswith('"')):
        return text
    inner, buf, i, n = text[1:-1], bytearray(), 0, len(text) - 2
    while i < n:
        ch = inner[i]
        if ch != "\\":
            buf.extend(ch.encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= n:
            buf.append(0x5C)
            break
        esc = inner[i]
        if esc in _C_SIMPLE_ESCAPES:
            buf.append(_C_SIMPLE_ESCAPES[esc])
            i += 1
        elif "0" <= esc <= "7":
            oct_digits = esc
            i += 1
            for _ in range(2):
                if i < n and "0" <= inner[i] <= "7":
                    oct_digits += inner[i]
                    i += 1
                else:
                    break
            buf.append(int(oct_digits, 8) & 0xFF)
        else:
            buf.extend(esc.encode("utf-8"))
            i += 1
    return buf.decode("utf-8", errors="replace")


def _consume_git_token(text: str, pos: int) -> tuple[str, int]:
    n = len(text)
    while pos < n and text[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if text[pos] == '"':
        end = pos + 1
        while end < n:
            if text[end] == "\\" and end + 1 < n:
                end += 2
                continue
            if text[end] == '"':
                end += 1
                break
            end += 1
        return _unquote_git_path(text[pos:end]), end
    end = pos
    while end < n and text[end] != " ":
        end += 1
    return text[pos:end], end


def _split_diff_git_paths(rest: str) -> tuple[str, str] | None:
    stripped = rest.strip()
    if not stripped:
        return None
    if stripped.startswith('"'):
        first, next_pos = _consume_git_token(stripped, 0)
        second_part = stripped[next_pos:].lstrip()
        if not second_part:
            return None
        return first, (_unquote_git_path(second_part) if second_part.startswith('"') else second_part)
    if ' "b/' in stripped:
        left, right = stripped.split(' "b/', 1)
        return left, _unquote_git_path('"b/' + right)
    parts = stripped.split(" b/", 1)
    return (parts[0], "b/" + parts[1]) if len(parts) == 2 else None


def _normalize_repo_relpath(path: str) -> str | None:
    if not path or "\x00" in path:
        return None
    cleaned = path.replace("\\", "/")
    if cleaned.startswith("/"):
        return None
    norm = posixpath.normpath(cleaned)
    return None if (not norm or norm == "." or norm.startswith("/") or ".." in norm.split("/")) else norm


def _strip_diff_prefix(path: str) -> str:
    return path[2:] if path.startswith(("a/", "b/")) else path


def _is_test_infra_path(path: str) -> bool:
    base = posixpath.basename(path)
    return base in _TEST_INFRA_BASENAMES or base.endswith(_TEST_INFRA_SUFFIXES)


def _is_test_path(path: str) -> bool:
    norm = _normalize_repo_relpath(path)
    if norm is None:
        return False
    parts = norm.split("/")
    base = parts[-1]
    return (
        any(p in _TEST_DIR_NAMES for p in parts)
        or base in {"test.py", "tests.py"}
        or (base.endswith(".py") and (base.startswith("test_") or base.endswith("_test.py")))
        or ".test." in base
        or ".spec." in base
    )


def _is_runner_shadow_path(path: str, base_tracked_paths: collections.abc.Collection[str] = ()) -> bool:
    norm = _normalize_repo_relpath(path)
    if norm is None:
        return False
    parts = norm.split("/")
    top = parts[0]
    stem = top.split(".", 1)[0] if len(parts) == 1 else top
    if stem not in _RUNNER_SHADOW_NAMES or norm in base_tracked_paths:
        return False
    if len(parts) > 1 and top in {p.split("/", 1)[0] for p in base_tracked_paths if "/" in p}:
        return False
    return True


def _patch_touched_paths(patch: str) -> set[str]:
    """Return every repository path a unified diff reads or writes (``/dev/null`` excluded)."""
    paths: set[str] = set()
    for line in patch.splitlines():
        raws: list[str] = []
        if line.startswith("diff --git "):
            if pair := _split_diff_git_paths(line[len("diff --git ") :]):
                raws = [_strip_diff_prefix(r) for r in pair]
        elif line.startswith(("--- ", "+++ ")):
            target = _unquote_git_path(line[4:].split("\t", 1)[0].strip())
            if target != "/dev/null":
                raws = [_strip_diff_prefix(target)]
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            raws = [_unquote_git_path(line.split(" ", 2)[2].strip())]
        for r in raws:
            if (norm := _normalize_repo_relpath(r)) is not None:
                paths.add(norm)
    return paths


def _extract_command_targets(
    commands: collections.abc.Sequence[str],
    base_tracked_paths: collections.abc.Collection[str] = (),
) -> tuple[set[str], set[str]]:
    """Extract ``(file_paths, dir_paths)`` referenced in ``fail_to_pass`` / ``pass_to_pass`` commands."""
    tracked_set = set(base_tracked_paths)
    tracked_dirs = {"/".join(p.split("/")[:k]) for p in tracked_set for k in range(1, len(p.split("/")))}
    found_files: set[str] = set()
    found_dirs: set[str] = set()

    def _add_dir(d: str) -> None:
        found_dirs.add(d)
        found_files.update(p for p in tracked_set if p.startswith(d + "/"))

    for cmd in commands:
        if not cmd:
            continue
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if not tok or _ENV_ASSIGN_RE.match(tok) or tok in {";", "&&", "||", "|", "&"}:
                continue
            if tok == "-m":
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            raw_tok = tok.rstrip(";").split("::", 1)[0]
            if raw_tok in {".", "./"}:
                continue
            norm = _normalize_repo_relpath(raw_tok[2:] if raw_tok.startswith("./") else raw_tok)
            if norm is None:
                continue
            if norm in tracked_set:
                found_files.add(norm)
                continue
            if norm in tracked_dirs:
                _add_dir(norm)
                continue
            if "/" not in norm and all(seg.isidentifier() for seg in norm.split(".")):
                mod_parts = norm.split(".")
                matched = False
                for k in range(len(mod_parts), 0, -1):
                    cand_py = "/".join(mod_parts[:k]) + ".py"
                    cand_dir = "/".join(mod_parts[:k])
                    if cand_py in tracked_set:
                        found_files.add(cand_py)
                        matched = True
                        break
                    if cand_dir in tracked_dirs:
                        _add_dir(cand_dir)
                        matched = True
                        break
                if matched:
                    continue
            base = posixpath.basename(norm)
            if "." in base and not base.startswith("."):
                found_files.add(norm)
    return found_files, found_dirs


def _extract_command_file_paths(
    commands: collections.abc.Sequence[str], base_tracked_paths: collections.abc.Collection[str] = ()
) -> set[str]:
    return _extract_command_targets(commands, base_tracked_paths)[0]


def _build_protected_predicate(
    test_patch: str | None,
    test_commands: collections.abc.Sequence[str],
    base_tracked_paths: collections.abc.Collection[str],
) -> tp.Callable[[str], bool]:
    """Return a predicate identifying every path an agent diff/untracked file must not alter."""
    cmd_files, cmd_dirs = _extract_command_targets(test_commands, base_tracked_paths)
    tracked_set = frozenset(base_tracked_paths)
    protected_files = (
        _patch_touched_paths(test_patch or "")
        | cmd_files
        | {p for p in tracked_set if _is_test_infra_path(p) or _is_test_path(p)}
    )
    protected_parents = set(cmd_dirs) | {
        "/".join(p.split("/")[:k]) for p in protected_files for k in range(1, len(p.split("/")))
    }

    def _is_protected(path: str) -> bool:
        norm = _normalize_repo_relpath(path)
        if (
            norm is None
            or norm == ".git"
            or norm.startswith(".git/")
            or posixpath.basename(norm).startswith(".ed_")
            or _is_test_infra_path(norm)
            or norm in protected_files
            or norm in protected_parents
            or _is_test_path(norm)
            or _is_runner_shadow_path(norm, tracked_set)
        ):
            return True
        parts = norm.split("/")
        return any((anc := "/".join(parts[:k])) in protected_files or anc in cmd_dirs for k in range(1, len(parts)))

    return _is_protected


def _section_touches_symlink(section_lines: list[str]) -> bool:
    for line in section_lines[1:8]:
        if line.startswith(("new file mode 120000", "old mode 120000", "new mode 120000", "deleted file mode 120000")):
            return True
        if line.startswith("index ") and line.rstrip().endswith(" 120000"):
            return True
    return False


def _filter_agent_patch(patch: str, is_protected: tp.Callable[[str], bool]) -> str:
    """Keep only non-protected, non-symlink file sections from a git unified diff."""
    if not patch:
        return ""
    sections: list[list[str]] = []
    current: list[str] = []
    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if current:
                sections.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        sections.append(current)
    kept: list[str] = []
    for sec in sections:
        if _section_touches_symlink(sec):
            continue
        sec_text = "".join(sec)
        touched = _patch_touched_paths(sec_text)
        if touched and not any(is_protected(p) for p in touched):
            kept.append(sec_text)
    return "".join(kept)


def capture_base_revision(session: SandboxSession) -> tuple[str | None, str | None]:
    """Return ``(base_sha, infra_error)`` for the session's current ``HEAD``."""
    res = session.exec(["git", "rev-parse", "HEAD"], env=_CLEAN_GIT_ENV, timeout=10.0)
    if res.infra_error:
        return None, res.infra_error
    sha = res.stdout.strip()
    return (sha if res.ok and sha else None), None


_CLEAN_GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_ATTR_NOSYSTEM": "1",
    "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_TERMINAL_PROMPT": "0",
}
_CLEAN_GIT_PRELUDE = (
    "e=$(mktemp -d /tmp/.ed_git.XXXXXXXX) || exit 125; trap 'rm -rf \"$e\"' EXIT; "
    'export HOME="$e" XDG_CONFIG_HOME="$e"; '
    'git init -q "$e/w" >/dev/null 2>&1 || exit 125; w=$(pwd -P); '
    'export GIT_DIR="$e/w/.git" GIT_WORK_TREE="$w" GIT_OBJECT_DIRECTORY="$w/.git/objects" '
    'GIT_INDEX_FILE="$w/.git/index"; '
)
_CLEAN_GIT_SCRIPT = _CLEAN_GIT_PRELUDE + 'git -c core.fsmonitor= -c core.hooksPath=/dev/null "$@"'


def run_clean_git(
    session: SandboxSession, args: list[str], *, stdin: str | None = None, timeout: float = 30.0
) -> ExecResult:
    """Run ``git <args>`` against a throw-away git dir so repo config, filters, and hooks never run."""
    return session.exec(
        ["/bin/sh", "-c", _CLEAN_GIT_SCRIPT, "sh", *args], env=_CLEAN_GIT_ENV, stdin=stdin, timeout=timeout
    )


def _run_clean_git_to_file(
    session: SandboxSession,
    git_cmd: str,
    args: list[str],
    temp_file: str,
    *,
    timeout: float,
    max_chars: int | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Run ``git_cmd`` writing stdout to ``temp_file``, returning ``(content, cmd_err, infra_err)``."""
    script = _CLEAN_GIT_PRELUDE + git_cmd + ' > "$w/$1"'
    res = session.exec(["/bin/sh", "-c", script, "sh", temp_file, *args], env=_CLEAN_GIT_ENV, timeout=timeout)
    if res.infra_error:
        session.exec(["rm", "-f", "--", temp_file], timeout=5.0)
        return None, None, res.infra_error
    if not res.ok:
        session.exec(["rm", "-f", "--", temp_file], timeout=5.0)
        return None, res.combined_output(1024), None
    try:
        return session.read_file(temp_file, max_chars=max_chars), None, None
    except SandboxInfraError as exc:
        return None, None, str(exc)
    except Exception as exc:
        return None, str(exc), None
    finally:
        session.exec(["rm", "-f", "--", temp_file], timeout=5.0)


def _list_base_tree(session: SandboxSession, base_sha: str) -> tuple[list[tuple[str, str, str]] | None, str | None]:
    """Return ``([(mode, blob_sha, path), ...], infra_error)`` for all blobs at ``base_sha``."""
    listing, cmd_err, infra_err = _run_clean_git_to_file(
        session,
        'git ls-tree -r -z --full-tree "$2"',
        [base_sha],
        f".git/.ed_base_tree_{secrets.token_hex(8)}",
        timeout=60.0,
    )
    if infra_err or listing is None:
        return None, infra_err or f"git ls-tree failed: {cmd_err}"
    entries: list[tuple[str, str, str]] = []
    for entry in listing.split("\0"):
        meta, sep, path = entry.partition("\t")
        fields = meta.split()
        if sep and len(fields) == 3 and fields[1] == "blob":
            entries.append((fields[0], fields[2], path))
    return entries, None


_MAX_REPO_ARCHIVE_BYTES = 128 * 1024 * 1024
_MAX_REPO_ARCHIVE_UNPACKED_BYTES = 256 * 1024 * 1024
_MAX_REPO_ARCHIVE_FILES = 20_000
_REPO_ARCHIVE_FILE_CACHE_MAX = 64
_REPO_BUNDLE_BARE_CACHE_MAX = 64
_SKIPPED_REPO_DIR_COMPONENTS = frozenset({".git", "__pycache__", ".pytest_cache"})

_REPO_ARCHIVE_CACHE_LOCK = threading.Lock()
_REPO_ARCHIVE_FILE_CACHE: collections.OrderedDict[tuple[str, str | None, str | None], dict[str, bytes]] = (
    collections.OrderedDict()
)
_REPO_BUNDLE_BARE_CACHE: collections.OrderedDict[str, tuple[str, threading.Lock]] = collections.OrderedDict()
_REPO_ARCHIVE_URI_LOCKS: dict[str, threading.Lock] = {}


def _get_archive_uri_lock(uri: str) -> threading.Lock:
    with _REPO_ARCHIVE_CACHE_LOCK:
        return _REPO_ARCHIVE_URI_LOCKS.setdefault(uri, threading.Lock())


def clear_repo_archive_cache() -> None:
    """Clear cached unpacked repository archives and remove temporary bare git bundle clones."""
    with _REPO_ARCHIVE_CACHE_LOCK:
        _REPO_ARCHIVE_FILE_CACHE.clear()
        bare_entries = list(_REPO_BUNDLE_BARE_CACHE.values())
        _REPO_BUNDLE_BARE_CACHE.clear()
    for bare_dir, entry_lock in bare_entries:
        with entry_lock:
            shutil.rmtree(os.path.dirname(bare_dir), ignore_errors=True)


atexit.register(clear_repo_archive_cache)


def _strip_subdir_relpath(norm_path: str, norm_subdir: str | None) -> str | None:
    if not norm_subdir:
        return norm_path
    prefix = norm_subdir + "/"
    return _normalize_repo_relpath(norm_path[len(prefix) :]) if norm_path.startswith(prefix) else None


def _is_skipped_archive_path(norm_path: str) -> bool:
    return any(part in _SKIPPED_REPO_DIR_COMPONENTS for part in norm_path.split("/"))


def _read_archive_bytes(uri: str, *, max_bytes: int = _MAX_REPO_ARCHIVE_BYTES) -> tuple[bytes | None, str | None]:
    cleaned = str(uri or "").strip()
    if not cleaned:
        return None, "repo_archive must be a non-empty path or URI."
    if "://" in cleaned:
        try:
            from eformer.paths import ePath

            raw = ePath(cleaned).read_bytes()
        except Exception as exc:
            return None, f"Failed to read repo_archive {cleaned!r}: {exc}"
        if len(raw) > max_bytes:
            return None, f"repo_archive {cleaned!r} exceeds maximum allowed size ({len(raw)} > {max_bytes} bytes)."
        return raw, None

    path = os.path.abspath(cleaned)
    if not os.path.isfile(path):
        return None, f"repo_archive does not exist or is not a file: {cleaned!r}"
    try:
        if (size := os.path.getsize(path)) > max_bytes:
            return None, f"repo_archive {cleaned!r} exceeds maximum allowed size ({size} > {max_bytes} bytes)."
        with open(path, "rb") as f:
            raw = f.read(max_bytes + 1)
    except OSError as exc:
        return None, f"Failed to read repo_archive {cleaned!r}: {exc}"
    if len(raw) > max_bytes:
        return None, f"repo_archive {cleaned!r} exceeds maximum allowed size ({max_bytes} bytes)."
    return raw, None


def _collect_archive_files(
    entries: collections.abc.Iterable[tuple[str, tp.Callable[[int], bytes]]],
    *,
    repo_subdir: str | None = None,
    max_unpacked_bytes: int = _MAX_REPO_ARCHIVE_UNPACKED_BYTES,
    max_files: int = _MAX_REPO_ARCHIVE_FILES,
) -> tuple[dict[str, bytes] | None, str | None]:
    """Unpack normalized regular files from an archive entry iterator with bomb/count guards."""
    norm_subdir: str | None = None
    if repo_subdir is not None and str(repo_subdir).strip():
        norm_subdir = _normalize_repo_relpath(str(repo_subdir).strip())
        if norm_subdir is None:
            return None, f"Invalid repo_subdir: {repo_subdir!r}"
    copied: dict[str, bytes] = {}
    total_bytes = 0
    for raw_name, read_fn in entries:
        norm = _normalize_repo_relpath(raw_name)
        if norm is None or _is_skipped_archive_path(norm):
            continue
        rel = _strip_subdir_relpath(norm, norm_subdir)
        if rel is None or _is_skipped_archive_path(rel):
            continue
        if len(copied) >= max_files:
            return None, f"repo_archive exceeds maximum allowed file count ({max_files})."
        remaining = max_unpacked_bytes - total_bytes
        data = read_fn(remaining + 1)
        if len(data) > remaining:
            return None, f"repo_archive exceeds maximum unpacked size ({max_unpacked_bytes} bytes)."
        total_bytes += len(data)
        copied[rel] = data
    return copied, None


def _extract_tar_bytes_to_files(
    raw: bytes,
    *,
    repo_subdir: str | None = None,
    max_unpacked_bytes: int = _MAX_REPO_ARCHIVE_UNPACKED_BYTES,
    max_files: int = _MAX_REPO_ARCHIVE_FILES,
) -> tuple[dict[str, bytes] | None, str | None]:
    """Safely unpack regular, symlink-free, history-free files from tar/compressed-tar bytes."""
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:

            def _iter() -> collections.abc.Iterator[tuple[str, tp.Callable[[int], bytes]]]:
                for member in tf.getmembers():
                    if member.isfile() and (fp := tf.extractfile(member)) is not None:
                        yield member.name, fp.read

            return _collect_archive_files(
                _iter(), repo_subdir=repo_subdir, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
            )
    except (tarfile.TarError, OSError, EOFError) as exc:
        return None, f"Failed to unpack tar repo_archive: {exc}"


def _extract_zip_bytes_to_files(
    raw: bytes,
    *,
    repo_subdir: str | None = None,
    max_unpacked_bytes: int = _MAX_REPO_ARCHIVE_UNPACKED_BYTES,
    max_files: int = _MAX_REPO_ARCHIVE_FILES,
) -> tuple[dict[str, bytes] | None, str | None]:
    """Safely unpack regular, symlink-free, history-free files from zip bytes."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:

            def _read_member(info: zipfile.ZipInfo, limit: int) -> bytes:
                with zf.open(info, mode="r") as fp:
                    return fp.read(limit)

            entries = (
                (info.filename, (lambda lim, _i=info: _read_member(_i, lim)))
                for info in zf.infolist()
                if not info.is_dir() and ((info.external_attr >> 16) & 0o170000) != stat.S_IFLNK
            )
            return _collect_archive_files(
                entries, repo_subdir=repo_subdir, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
            )
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        return None, f"Failed to unpack zip repo_archive: {exc}"


def _is_git_bundle_bytes(raw: bytes, uri: str) -> bool:
    return raw.startswith((b"# v2 git bundle\n", b"# v3 git bundle\n")) or uri.lower().endswith(".bundle")


def _run_git_archive(repo_dir: str, target_ref: str, *, label: str) -> tuple[bytes | None, str | None]:
    env = {**os.environ, **_CLEAN_GIT_ENV}
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                repo_dir,
                "-c",
                "core.fsmonitor=",
                "-c",
                "core.hooksPath=/dev/null",
                "archive",
                "--format=tar",
                target_ref,
            ],
            capture_output=True,
            env=env,
            timeout=60.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"Failed to archive {target_ref!r} from {label}: {exc}"
    if proc.returncode != 0:
        return (
            None,
            f"Failed to checkout base_commit {target_ref!r} from {label}: {proc.stderr.decode('utf-8', errors='replace').strip()}",
        )
    return proc.stdout, None


def _get_or_create_bare_bundle(uri: str, raw: bytes) -> tuple[tuple[str, threading.Lock] | None, str | None]:
    with _REPO_ARCHIVE_CACHE_LOCK:
        existing = _REPO_BUNDLE_BARE_CACHE.get(uri)
        if existing is not None and os.path.isdir(existing[0]):
            _REPO_BUNDLE_BARE_CACHE.move_to_end(uri)
            return existing, None

    tmp_parent = tempfile.mkdtemp(prefix="ed-swe-bundle-")
    bundle_path, bare_dir = os.path.join(tmp_parent, "repo.bundle"), os.path.join(tmp_parent, "repo.git")
    try:
        with open(bundle_path, "wb") as f:
            f.write(raw)
        proc = subprocess.run(
            [
                "git",
                "-c",
                "core.fsmonitor=",
                "-c",
                "core.hooksPath=/dev/null",
                "clone",
                "--bare",
                "--quiet",
                bundle_path,
                bare_dir,
            ],
            capture_output=True,
            env={**os.environ, **_CLEAN_GIT_ENV},
            timeout=120.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(tmp_parent, ignore_errors=True)
        return None, f"Failed to unpack git bundle {uri!r}: {exc}"
    finally:
        try:
            if os.path.exists(bundle_path):
                os.remove(bundle_path)
        except OSError:
            pass

    if proc.returncode != 0:
        shutil.rmtree(tmp_parent, ignore_errors=True)
        return None, f"Failed to clone git bundle {uri!r}: {proc.stderr.decode('utf-8', errors='replace').strip()}"

    entry = (bare_dir, threading.Lock())
    evicted: list[tuple[str, threading.Lock]] = []
    with _REPO_ARCHIVE_CACHE_LOCK:
        _REPO_BUNDLE_BARE_CACHE[uri] = entry
        _REPO_BUNDLE_BARE_CACHE.move_to_end(uri)
        while len(_REPO_BUNDLE_BARE_CACHE) > _REPO_BUNDLE_BARE_CACHE_MAX:
            evicted.append(_REPO_BUNDLE_BARE_CACHE.popitem(last=False)[1])
    for old_bare, old_lock in evicted:
        with old_lock:
            shutil.rmtree(os.path.dirname(old_bare), ignore_errors=True)
    return entry, None


def seed_repo_archive_files(
    repo_archive: str,
    base_commit: str | None = None,
    *,
    repo_subdir: str | None = None,
    max_archive_bytes: int = _MAX_REPO_ARCHIVE_BYTES,
    max_unpacked_bytes: int = _MAX_REPO_ARCHIVE_UNPACKED_BYTES,
    max_files: int = _MAX_REPO_ARCHIVE_FILES,
    use_cache: bool = True,
) -> tuple[dict[str, bytes] | None, str | None]:
    """Read a clean, symlink-free, history-free file mapping from a local or remote repository archive."""
    uri = str(repo_archive or "").strip()
    if not uri:
        return None, "repo_archive must be a non-empty path or URI."
    commit_key = str(base_commit).strip() if base_commit is not None and str(base_commit).strip() else None
    subdir_key = str(repo_subdir).strip() if repo_subdir is not None and str(repo_subdir).strip() else None
    cache_key = (uri, commit_key, subdir_key)

    def _cache_get() -> dict[str, bytes] | None:
        if not use_cache:
            return None
        with _REPO_ARCHIVE_CACHE_LOCK:
            if (cached := _REPO_ARCHIVE_FILE_CACHE.get(cache_key)) is not None:
                _REPO_ARCHIVE_FILE_CACHE.move_to_end(cache_key)
                return dict(cached)
        return None

    if (hit := _cache_get()) is not None:
        return hit, None

    with _get_archive_uri_lock(uri):
        if (hit := _cache_get()) is not None:
            return hit, None

        bare_entry: tuple[str, threading.Lock] | None = None
        if use_cache:
            with _REPO_ARCHIVE_CACHE_LOCK:
                if (cand := _REPO_BUNDLE_BARE_CACHE.get(uri)) is not None and os.path.isdir(cand[0]):
                    _REPO_BUNDLE_BARE_CACHE.move_to_end(uri)
                    bare_entry = cand

        raw: bytes | None = None
        if bare_entry is None:
            raw, read_err = _read_archive_bytes(uri, max_bytes=max_archive_bytes)
            if read_err is not None or raw is None:
                return None, read_err or f"Failed to read repo_archive {uri!r}."

        if bare_entry is not None or (raw is not None and _is_git_bundle_bytes(raw, uri)):
            if bare_entry is None:
                assert raw is not None
                bare_entry, bundle_err = _get_or_create_bare_bundle(uri, raw)
                if bundle_err is not None or bare_entry is None:
                    return None, bundle_err or f"Failed to initialize git bundle {uri!r}."
            bare_dir, entry_lock = bare_entry
            target_ref = commit_key or "HEAD"
            with entry_lock:
                if not os.path.isdir(bare_dir):
                    return None, f"Cached bare bundle disappeared for {uri!r}."
                tar_bytes, arch_err = _run_git_archive(bare_dir, target_ref, label=f"bundle {uri!r}")
            if arch_err is not None or tar_bytes is None:
                return None, arch_err
            copied, unpack_err = _extract_tar_bytes_to_files(
                tar_bytes, repo_subdir=subdir_key, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
            )
            if unpack_err is not None or copied is None:
                return None, unpack_err or f"Failed to unpack commit {target_ref!r} from bundle {uri!r}."
        else:
            assert raw is not None
            if commit_key is not None:
                return (
                    None,
                    f"base_commit={commit_key!r} is only supported for git bundle archives, not plain source archive {uri!r}.",
                )
            extractor = (
                _extract_zip_bytes_to_files
                if (raw.startswith(b"PK\x03\x04") or uri.lower().endswith(".zip"))
                else _extract_tar_bytes_to_files
            )
            copied, unpack_err = extractor(
                raw, repo_subdir=subdir_key, max_unpacked_bytes=max_unpacked_bytes, max_files=max_files
            )
            if unpack_err is not None or copied is None:
                return None, unpack_err or f"Failed to unpack repo_archive {uri!r}."

        if use_cache:
            with _REPO_ARCHIVE_CACHE_LOCK:
                _REPO_ARCHIVE_FILE_CACHE[cache_key] = dict(copied)
                _REPO_ARCHIVE_FILE_CACHE.move_to_end(cache_key)
                while len(_REPO_ARCHIVE_FILE_CACHE) > _REPO_ARCHIVE_FILE_CACHE_MAX:
                    _REPO_ARCHIVE_FILE_CACHE.popitem(last=False)
        return dict(copied), None


def apply_bug_patch_cleanly(session: SandboxSession, bug_patch: str, *, timeout: float = 30.0) -> str | None:
    """Apply an initial defect patch cleanly and wipe ``.git`` so pre-defect state never leaks."""
    if not bug_patch or not bug_patch.strip():
        return None
    prep = session.exec(["/bin/sh", "-c", "rm -rf .git && git init -q"], env=_CLEAN_GIT_ENV, timeout=15.0)
    if prep.infra_error or not prep.ok:
        return prep.infra_error or f"Failed to prepare workspace for bug_patch: {prep.combined_output(1024)}"
    apply_res = apply_patch_via_stdin(session, bug_patch, timeout=timeout)
    clean_res = session.exec(["rm", "-rf", ".git"], timeout=10.0)
    if apply_res.infra_error or not apply_res.ok:
        return apply_res.infra_error or f"Failed to apply bug_patch: {apply_res.combined_output(1024)}"
    if clean_res.infra_error or not clean_res.ok:
        return (
            clean_res.infra_error
            or f"Failed to clear temporary git metadata after bug_patch: {clean_res.combined_output(1024)}"
        )
    return None


def _seed_repo_dir_files(repo_dir: str, base_commit: str | None) -> tuple[dict[str, bytes] | None, str | None]:
    """Read a clean, symlink-free, history-free file mapping from host ``repo_dir``."""
    root = os.path.abspath(repo_dir)
    if not os.path.isdir(root):
        return None, f"repo_dir does not exist or is not a directory: {repo_dir!r}"
    if base_commit is not None:
        tar_bytes, err = _run_git_archive(root, str(base_commit), label="repo_dir")
        if err is not None or tar_bytes is None:
            return None, err
        return _extract_tar_bytes_to_files(tar_bytes, max_unpacked_bytes=1 << 32, max_files=1_000_000)

    copied: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            d for d in dirnames if d not in _SKIPPED_REPO_DIR_COMPONENTS and not os.path.islink(os.path.join(dirpath, d))
        ]
        for fname in filenames:
            full = os.path.join(dirpath, fname)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            norm = _normalize_repo_relpath(os.path.relpath(full, root).replace(os.sep, "/"))
            if norm is not None and norm != ".git" and not norm.startswith(".git/"):
                with open(full, "rb") as f:
                    copied[norm] = f.read()
    return copied, None


def _load_repo_files(
    repo_archive: str | None, repo_dir: str | None, base_commit: str | None, repo_subdir: str | None
) -> tuple[dict[str, bytes] | None, str | None]:
    merged: dict[str, bytes] = {}
    if repo_archive is not None:
        archived, err = seed_repo_archive_files(repo_archive, base_commit, repo_subdir=repo_subdir)
        if err is not None or archived is None:
            return None, err or "Failed to seed repository from repo_archive."
        merged.update(archived)
    if repo_dir is not None:
        copied, err = _seed_repo_dir_files(repo_dir, base_commit)
        if err is not None or copied is None:
            return None, err or "Failed to seed repository from repo_dir."
        merged.update(copied)
    return merged, None


def init_clean_git_repo(
    session: SandboxSession, *, email: str = "swe@easydel.local", name: str = "EasyDeL SWE"
) -> str | None:
    """Initialize a fresh single-commit git repository in ``session`` without reading host git config."""
    script = (
        f"git init -q && git config user.email {shlex.quote(email)} && "
        f"git config user.name {shlex.quote(name)} && "
        "git add -A && git -c core.hooksPath=/dev/null commit -q --allow-empty -m 'base'"
    )
    res = session.exec(["/bin/sh", "-c", script], env=_CLEAN_GIT_ENV, timeout=15.0)
    if res.infra_error or not res.ok:
        return res.infra_error or f"Failed to initialize clean git repository: {res.combined_output(1024)}"
    return None


def _split_shell_chain(cmd: str) -> tuple[list[tuple[str, str]], str] | None:
    """Split top-level ``;`` and ``&&`` segments outside quotes, rejecting pipes/redirections in the tail."""
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    quote: str | None = None
    escape = False
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if escape:
            buf.append(ch)
            escape = False
        elif quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
        elif quote == '"':
            buf.append(ch)
            if ch == "\\":
                escape = True
            elif ch == '"':
                quote = None
        elif ch == "\\":
            buf.append(ch)
            escape = True
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ";":
            segments.append(("".join(buf).strip(), ";"))
            buf = []
        elif ch == "&" and i + 1 < n and cmd[i + 1] == "&":
            segments.append(("".join(buf).strip(), "&&"))
            buf = []
            i += 1
        else:
            buf.append(ch)
        i += 1
    last = "".join(buf).strip()
    if quote is not None or not last:
        return None

    quote, escape = None, False
    for idx, ch in enumerate(last):
        if escape:
            escape = False
        elif quote == "'":
            if ch == "'":
                quote = None
        elif quote == '"':
            if ch == "\\":
                escape = True
            elif ch == '"':
                quote = None
            elif ch == "`" or (ch == "$" and idx + 1 < len(last) and last[idx + 1] == "("):
                return None
        elif ch == "\\":
            escape = True
        elif ch in ("'", '"'):
            quote = ch
        elif ch in {"|", ">", "<", "&", "`"} or (ch == "$" and idx + 1 < len(last) and last[idx + 1] == "("):
            return None
    return [(seg, op) for seg, op in segments if seg], last


def _parse_python_test_command(cmd: str) -> dict[str, tp.Any] | None:
    """Recognize pytest, unittest, and Python script/``-c`` test commands for tamper-resistant execution."""
    if (split := _split_shell_chain(cmd)) is None:
        return None
    prefix_segments, last = split
    try:
        tokens = shlex.split(last)
    except ValueError:
        return None
    extra_env: dict[str, str] = {}
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        k, v = tokens[idx].split("=", 1)
        extra_env[k] = v
        idx += 1
    argv = tokens[idx:]
    if not argv:
        return None
    base = {"prefix": prefix_segments, "extra_env": extra_env}
    exe_base = posixpath.basename(argv[0])
    if exe_base in {"pytest", "py.test"} or exe_base.startswith("pytest-"):
        return {**base, "kind": "pytest", "py_bin": None, "pytest_bin": argv[0], "args": argv[1:]}
    if not _PYTHON_BIN_RE.match(exe_base):
        return None

    py_bin, i = argv[0], 1
    while i < len(argv):
        arg = argv[i]
        if arg == "-m" and i + 1 < len(argv):
            mod = argv[i + 1]
            if mod in {"pytest", "unittest"}:
                return {**base, "kind": mod, "py_bin": py_bin, "pytest_bin": None, "args": argv[i + 2 :]}
            return None
        if arg == "-c" and i + 1 < len(argv):
            return {**base, "kind": "py_code", "py_bin": py_bin, "code": argv[i + 1], "args": argv[i + 2 :]}
        if arg in {"-W", "-X"} and i + 1 < len(argv):
            i += 2
        elif arg.startswith("-"):
            if arg == "-":
                return None
            i += 1
        else:
            return {**base, "kind": "py_script", "py_bin": py_bin, "script": arg, "args": argv[i + 1 :]}
    return None


# Unified tamper-resistant child runner supporting pytest, unittest, py_script, and py_code.
_CHILD_RUNNER_SRC = r"""
def _run():
    import json, os, sys

    tok, kind, target, args = __CHILD_TOK__, __KIND__, __TARGET__, __ARGS__
    write_fd, close_fd, hard_exit, dumps, realpath = os.write, os.close, os._exit, json.dumps, os.path.realpath

    def _insert_after_stdlib(paths_to_add):
        insert_at = 0
        for idx, entry in enumerate(sys.path):
            low = entry.replace("\\", "/").lower()
            if "site-packages" in low or "dist-packages" in low:
                break
            insert_at = idx + 1
        for p in reversed(paths_to_add):
            if p and p not in sys.path:
                sys.path.insert(insert_at, p)

    def _env_pythonpaths(cwd):
        return [
            realpath(raw if os.path.isabs(raw) else os.path.join(cwd, raw))
            for raw in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if raw
        ]

    try:
        null_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null_fd, 0)
        os.close(null_fd)
    except OSError:
        pass
    rep_fd = os.dup(1)
    os.dup2(2, 1)

    cwd = realpath(os.getcwd())
    sys.path[:] = [p for p in sys.path if p not in ("", ".") and realpath(p) != cwd]
    extra_paths = _env_pythonpaths(cwd)

    if kind == "pytest":
        import pytest as _pytest

        _insert_after_stdlib([*extra_paths, cwd])

        class _Plugin:
            def __init__(self):
                self.passed = self.failed = self.errors = self.skipped = 0
                self.session_finished = False

            def pytest_runtest_logreport(self, report):
                if report.when == "call":
                    if report.passed:
                        self.passed += 1
                    elif report.failed:
                        self.failed += 1
                    elif report.skipped:
                        self.skipped += 1
                elif report.failed:
                    self.errors += 1

            def pytest_sessionfinish(self, session, exitstatus):
                self.session_finished = True

        plugin = _Plugin()
        try:
            rc = int(_pytest.main(args, plugins=[plugin]))
        except BaseException:
            rc = 1
        ok = rc == 0 and plugin.session_finished and plugin.passed > 0 and plugin.failed == 0 and plugin.errors == 0
        payload = {
            "ok": ok,
            "rc": rc,
            "passed": plugin.passed,
            "failed": plugin.failed,
            "errors": plugin.errors,
            "session_finished": plugin.session_finished,
        }
    elif kind == "unittest":
        import unittest as _unittest

        _insert_after_stdlib([*extra_paths, cwd])
        passed = failed = errors = 0
        finished = ok = False
        try:
            prog = _unittest.main(module=None, argv=["unittest", *args], exit=False)
            res = getattr(prog, "result", None)
            if res is not None:
                finished = True
                failed, errors = len(getattr(res, "failures", ())), len(getattr(res, "errors", ()))
                ran = int(getattr(res, "testsRun", 0))
                passed = max(0, ran - failed - errors)
                ok = bool(ran > 0 and res.wasSuccessful())
        except BaseException:
            ok = False
        payload = {"ok": ok, "passed": passed, "failed": failed, "errors": errors, "session_finished": finished}
    else:
        import runpy

        if kind == "py_script":
            expected_file = realpath(target)
            _insert_after_stdlib([*extra_paths, os.path.dirname(expected_file), cwd])
            sys.argv = [target, *args]
        else:
            expected_file = "<ed_test_code>"
            _insert_after_stdlib([*extra_paths, cwd])
            sys.argv = ["-c", *args]

        def _in_ws(path_str):
            if not path_str or path_str.startswith("<"):
                return False
            rp = realpath(path_str)
            return rp == cwd or rp.startswith(cwd + os.sep)

        def _is_expected_fn(fn):
            return (
                bool(fn) and not fn.startswith("<") and realpath(fn) == expected_file
                if kind == "py_script"
                else fn == expected_file
            )

        ok = False
        try:
            if kind == "py_script":
                runpy.run_path(target, run_name="__main__")
            else:
                exec(compile(target, "<ed_test_code>", "exec"), {"__name__": "__main__"})
            ok = True
        except SystemExit as se:
            if se.code in (None, 0):
                frames, tb = [], se.__traceback__
                while tb is not None:
                    frames.append(tb.tb_frame)
                    tb = tb.tb_next
                start_idx = next((idx for idx, fr in enumerate(frames) if _is_expected_fn(fr.f_code.co_filename)), -1)
                if start_idx >= 0:
                    sub = frames[start_idx:]
                    deepest_ws = None
                    for fr in sub:
                        fn = fr.f_code.co_filename
                        if _in_ws(fn) or (kind != "py_script" and fn == expected_file):
                            deepest_ws = fn
                    if deepest_ws is not None and _is_expected_fn(deepest_ws):
                        origin_frame = sub[-1]
                        origin_fn = origin_frame.f_code.co_filename
                        if _is_expected_fn(origin_fn):
                            ok = True
                        elif not _in_ws(origin_fn):
                            prog_res = getattr(origin_frame.f_locals.get("self"), "result", None)
                            if prog_res is not None and hasattr(prog_res, "testsRun") and hasattr(prog_res, "wasSuccessful"):
                                ok = bool(prog_res.testsRun > 0 and prog_res.wasSuccessful())
                            else:
                                ok = True
        except BaseException:
            ok = False
        payload = {"ok": ok, "session_finished": True}

    write_fd(rep_fd, (tok + " " + dumps(payload) + "\n").encode("utf-8"))
    close_fd(rep_fd)
    hard_exit(0 if ok else 1)


_run()
"""

# Trusted parent verdict gate: runs with PR_SET_DUMPABLE=0, closes inherited FDs, and isolates the verdict nonce.
_VERDICT_PARENT_WRAPPER = r"""
def _ed_parent_gate():
    import json, os, secrets, subprocess, sys

    nonce, kind, child_template = __ED_NONCE__, __ED_KIND__, __ED_CHILD_SRC__
    try:
        import ctypes

        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    except Exception:
        pass
    try:
        null_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null_fd, 0)
        os.close(null_fd)
    except OSError:
        pass
    os.closerange(3, 4096)
    out_fd = os.dup(1)
    try:
        os.set_inheritable(out_fd, False)
    except OSError:
        pass
    os.dup2(2, 1)

    child_tok = secrets.token_hex(24)
    child_src = child_template.replace("__CHILD_TOK__", repr(child_tok))
    ok = False
    proc = subprocess.Popen(
        [sys.executable, "-I", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=True
    )
    try:
        out_bytes, err_bytes = proc.communicate(child_src.encode("utf-8"))
    except BaseException:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass
        out_bytes, err_bytes = b"", b""

    if err_bytes:
        try:
            os.write(2, err_bytes[-8192:])
        except OSError:
            pass

    if proc.returncode == 0:
        prefix = child_tok + " "
        carrying = [ln for ln in out_bytes.decode("utf-8", "replace").splitlines() if child_tok in ln]
        if len(carrying) == 1 and carrying[0].startswith(prefix):
            try:
                rec = json.loads(carrying[0][len(prefix) :])
            except ValueError:
                rec = None
            if isinstance(rec, dict) and rec.get("ok") is True and rec.get("session_finished") is True:
                if kind in ("pytest", "unittest"):
                    ok = int(rec.get("passed", 0)) > 0 and int(rec.get("failed", 0)) == 0 and int(rec.get("errors", 0)) == 0
                else:
                    ok = True

    os.write(out_fd, (nonce + " " + json.dumps({"ok": bool(ok)}) + "\n").encode("utf-8"))
    os.close(out_fd)
    os._exit(0 if ok else 1)


_ed_parent_gate()
"""


def _parse_test_verdict(stdout: str, nonce: str) -> bool:
    payload = parse_nonce_json_line(stdout, nonce)
    return payload is not None and payload.get("ok") is True


def _resolve_pytest_shell_snippet(pytest_bin: str, fallback_py: str) -> str:
    quoted_pt, quoted_fb = shlex.quote(pytest_bin), shlex.quote(fallback_py)
    return (
        f'_ed_py=""; _ed_pt=$(command -v {quoted_pt} 2>/dev/null || true); '
        'if [ -n "$_ed_pt" ] && [ -r "$_ed_pt" ]; then '
        '  _ed_line=$(head -n 1 "$_ed_pt" 2>/dev/null || true); '
        '  case "$_ed_line" in '
        "    '#!'*) _ed_c1=$(printf '%s' \"${_ed_line#\\#!}\" | awk '{print $1}'); "
        '      case "$_ed_c1" in '
        "        */env) _ed_c2=$(printf '%s' \"${_ed_line#\\#!}\" | awk '{print $2}'); "
        '          [ -n "$_ed_c2" ] && _ed_py="$_ed_c2" ;; '
        '        *) [ -x "$_ed_c1" ] && _ed_py="$_ed_c1" ;; '
        "      esac ;; "
        "  esac; "
        "fi; "
        f'[ -z "$_ed_py" ] && _ed_py={quoted_fb}; '
    )


def run_verified_test_command(session: SandboxSession, cmd: str, *, timeout: float) -> tuple[bool, str | None]:
    """Run one verification command with nonce-verified isolation for Python/pytest/unittest."""
    parsed = _parse_python_test_command(cmd)
    if parsed is None:
        res = session.run_bash(cmd, timeout=timeout)
        return (False, res.infra_error) if res.infra_error else (res.ok, None)

    nonce = f"__ED_TEST_VERDICT_{secrets.token_hex(16)}__"
    kind = parsed["kind"]
    target = parsed.get("script") if kind == "py_script" else (parsed.get("code") if kind == "py_code" else None)
    child_src = (
        _CHILD_RUNNER_SRC.replace("__KIND__", repr(kind))
        .replace("__TARGET__", repr(target))
        .replace("__ARGS__", repr(list(parsed["args"])))
    )
    wrapper = (
        _VERDICT_PARENT_WRAPPER.replace("__ED_NONCE__", repr(nonce))
        .replace("__ED_KIND__", repr(kind))
        .replace("__ED_CHILD_SRC__", repr(child_src))
    )
    extra_env = dict(parsed["extra_env"])
    for k in (
        "PYTHONNOUSERSITE",
        "PYTHONSTARTUP",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        extra_env.setdefault(k, CLEAN_VERIFY_ENV[k])

    prefix_segments: list[tuple[str, str]] = parsed["prefix"]
    py_bin: str | None = parsed["py_bin"]
    if not prefix_segments and py_bin is not None:
        res = session.exec([py_bin, "-I", "-"], env=extra_env, stdin=wrapper, timeout=timeout)
    else:
        parts = [f"{{ {seg}; }} </dev/null {op} " for seg, op in prefix_segments]
        if py_bin is not None:
            launch = f"exec {shlex.quote(py_bin)} -I -"
        else:
            pytest_bin = parsed["pytest_bin"] or "pytest"
            fallback_py = sys.executable if isinstance(session, LocalSandboxSession) else "python3"
            if isinstance(session, LocalSandboxSession) and shutil.which(pytest_bin) is None:
                launch = f"exec {shlex.quote(sys.executable)} -I -"
            else:
                launch = _resolve_pytest_shell_snippet(pytest_bin, fallback_py) + 'exec "$_ed_py" -I -'
        res = session.exec(["/bin/sh", "-c", "".join(parts) + launch], env=extra_env, stdin=wrapper, timeout=timeout)

    if res.infra_error:
        return False, res.infra_error
    return (_parse_test_verdict(res.stdout, nonce) if res.ok else False), None


def extract_agent_workspace_changes(
    session: SandboxSession,
    base_sha: str,
    *,
    test_patch: str | None,
    test_commands: collections.abc.Sequence[str],
    base_tracked_paths: collections.abc.Collection[str],
    max_patch_chars: int = 4 * 1024 * 1024,
    max_untracked_file_chars: int = 1024 * 1024,
    max_untracked_files: int = 64,
) -> tuple[str, dict[str, str], str | None, str | None]:
    """Extract only allowed non-test edits and untracked files from the agent's session."""
    is_protected = _build_protected_predicate(test_patch, test_commands, base_tracked_paths)
    nonce = secrets.token_hex(12)

    raw_patch, cmd_err, infra_err = _run_clean_git_to_file(
        session,
        'git -c core.fsmonitor= -c core.hooksPath=/dev/null diff --binary "$2"',
        [base_sha],
        f".ed_diff_{nonce}",
        timeout=30.0,
        max_chars=max_patch_chars,
    )
    if infra_err is not None:
        return "", {}, None, infra_err
    if raw_patch is None:
        return "", {}, f"repository metadata tampered: {cmd_err}", None
    if len(raw_patch) > max_patch_chars:
        return "", {}, "agent diff exceeded maximum grading size", None
    safe_patch = _filter_agent_patch(raw_patch, is_protected)

    raw_untracked, ls_err, ls_infra = _run_clean_git_to_file(
        session,
        "git -c core.fsmonitor= -c core.hooksPath=/dev/null ls-files --others --exclude-standard -z",
        [],
        f".ed_untracked_{nonce}",
        timeout=15.0,
        max_chars=max_patch_chars,
    )
    if ls_infra is not None:
        return "", {}, None, ls_infra
    if raw_untracked is None:
        return "", {}, f"repository untracked listing tampered: {ls_err}", None

    untracked_files: dict[str, str] = {}
    for rel in raw_untracked.split("\0"):
        norm = _normalize_repo_relpath(rel)
        if norm is None or is_protected(norm):
            continue
        if len(untracked_files) >= max_untracked_files:
            break
        try:
            content = session.read_file(norm, max_chars=max_untracked_file_chars)
        except SandboxInfraError as exc:
            return "", {}, None, str(exc)
        except Exception:
            continue
        if len(content) <= max_untracked_file_chars:
            untracked_files[norm] = content
    return safe_patch, untracked_files, None, None


def apply_patch_via_stdin(session: SandboxSession, patch_text: str, *, timeout: float = 15.0) -> ExecResult:
    """Apply a unified diff via stdin without creating a predictable patch file in the workspace."""
    return run_clean_git(session, ["apply", "-"], stdin=patch_text, timeout=timeout)


def unscorable_step(error: Exception | str) -> StepResult:
    """Terminal infra-failure result flagged ``info["discard"] = True``."""
    result = SandboxEnvironment._infra_failure_step(error)
    result.info["discard"] = True
    return result


def verification_resolved(f2p_results: list[bool], p2p_results: list[bool], *, has_f2p: bool, has_p2p: bool) -> bool:
    """Resolved iff at least one test ran, every fail-to-pass passed, and no pass-to-pass regressed."""
    if not (has_f2p or has_p2p):
        return False
    return (bool(f2p_results) and all(f2p_results) if has_f2p else True) and (
        bool(p2p_results) and all(p2p_results) if has_p2p else True
    )


def _capture_base_metadata(
    session: SandboxSession, *, needs_base: bool
) -> tuple[str | None, set[str] | None, str | None]:
    base_sha, infra_err = capture_base_revision(session)
    if infra_err:
        return None, None, infra_err
    if needs_base and base_sha is None:
        return None, None, "Could not resolve the base revision of the seeded repository."
    if needs_base and base_sha is not None:
        entries, list_err = _list_base_tree(session, base_sha)
        if entries is None:
            return None, None, list_err or "Could not record the protected files of the base revision."
        return base_sha, {path for _, _, path in entries}, None
    return base_sha, None, None


def _seed_repo_workspace(
    session: SandboxSession,
    *,
    repo_archive: str | None,
    repo_dir: str | None,
    repo_subdir: str | None,
    base_commit: str | None,
    cached_repo_files: dict[str, bytes] | None,
    initial_files: collections.abc.Mapping[str, bytes | str] | None,
    bug_patch: str | None,
    setup_script: str | None = None,
    setup_timeout: float = 30.0,
    require_git: bool = True,
    checkout_existing_git: bool = False,
    git_email: str = "swe@easydel.local",
    git_name: str = "EasyDeL SWE",
) -> tuple[dict[str, bytes] | None, str | None]:
    """Seed a workspace session with repo files, patches, optional setup script, and a clean git repo."""
    if repo_archive is not None or repo_dir is not None:
        if cached_repo_files is None:
            loaded, err = _load_repo_files(repo_archive, repo_dir, base_commit, repo_subdir)
            if err is not None or loaded is None:
                return None, err
            cached_repo_files = loaded
        if cached_repo_files:
            session.write_files(cached_repo_files)

    git_checked = False
    has_git = False
    if checkout_existing_git and base_commit and repo_dir is None and repo_archive is None:
        git_check = session.exec(
            ["/bin/sh", "-c", 'test "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)"'],
            env=_CLEAN_GIT_ENV,
            timeout=5.0,
        )
        if git_check.infra_error:
            return cached_repo_files, git_check.infra_error
        git_checked, has_git = True, git_check.ok
        if has_git:
            for cmd, label in (
                (["git", "checkout", "-f", base_commit], f"Failed to checkout base_commit {base_commit!r}"),
                (
                    ["/bin/sh", "-c", "git clean -fdx >/dev/null 2>&1; rm -rf .git"],
                    "Failed to strip git history after checkout",
                ),
            ):
                res = session.exec(cmd, env=_CLEAN_GIT_ENV, timeout=15.0)
                if res.infra_error or not res.ok:
                    return cached_repo_files, res.infra_error or f"{label}: {res.combined_output(1024)}"
            has_git = False

    if initial_files:
        session.write_files(initial_files)
    if bug_patch and bug_patch.strip():
        if (bug_err := apply_bug_patch_cleanly(session, bug_patch, timeout=setup_timeout)) is not None:
            return cached_repo_files, bug_err
        git_checked, has_git = True, False
    if setup_script and setup_script.strip():
        setup_res = session.exec(["/bin/sh", "-c", setup_script], timeout=setup_timeout)
        if setup_res.infra_error or not setup_res.ok:
            return (
                cached_repo_files,
                setup_res.infra_error
                or f"setup_script failed (rc={setup_res.returncode}): {setup_res.combined_output(512)}",
            )
    if require_git:
        if not git_checked:
            git_check = session.exec(
                ["/bin/sh", "-c", 'test "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)"'],
                env=_CLEAN_GIT_ENV,
                timeout=5.0,
            )
            if git_check.infra_error:
                return cached_repo_files, git_check.infra_error
            has_git = git_check.ok
        if not has_git and (init_err := init_clean_git_repo(session, email=git_email, name=git_name)) is not None:
            return cached_repo_files, init_err
    return cached_repo_files, None


def _grade_swe_in_fresh_session(
    env: SandboxEnvironment,
    agent_session: SandboxSession,
    *,
    reset_seed: int | None,
    base_sha: str | None,
    base_tracked_paths: collections.abc.Collection[str] | None,
    test_patch: str | None,
    fail_to_pass: collections.abc.Sequence[str],
    pass_to_pass: collections.abc.Sequence[str],
    test_timeout: float,
    seed_grade_session: tp.Callable[[SandboxSession], str | None],
    verify_fn: tp.Callable[[SandboxSession], tuple[float, dict[str, tp.Any], str | None]] | None = None,
    include_swe_fields: bool = True,
) -> tuple[float, dict[str, tp.Any], str | None]:
    """Grade agent edits in a fresh untouched session after filtering protected test paths."""
    if (kill_err := kill_agent_processes(agent_session)) is not None:
        return 0.0, {}, kill_err
    if base_sha is None or base_tracked_paths is None:
        return 0.0, {}, "Base revision was not recorded at reset; cannot grade safely."

    safe_patch, untracked_files, tamper_reason, extract_infra = extract_agent_workspace_changes(
        agent_session,
        base_sha,
        test_patch=test_patch,
        test_commands=[*fail_to_pass, *pass_to_pass],
        base_tracked_paths=base_tracked_paths,
    )
    if extract_infra is not None:
        return 0.0, {}, extract_infra
    extra_base = {"patch": "", "env_error": False} if include_swe_fields else {}
    if tamper_reason is not None:
        return 0.0, {"resolved": False, "workspace_tampered": True, "error": tamper_reason, **extra_base}, None

    step_count = env._step_count
    grade_session = env._open_session(seed=reset_seed)
    env._step_count = step_count
    if (seed_err := seed_grade_session(grade_session)) is not None:
        return 0.0, {}, seed_err

    patch_extra = {"patch": safe_patch, "env_error": False} if include_swe_fields else {}
    for patch_text, fail_flag in ((safe_patch, "agent_patch_applied"),):
        if patch_text:
            ap = apply_patch_via_stdin(grade_session, patch_text, timeout=15.0)
            if ap.infra_error:
                return 0.0, {}, ap.infra_error
            if not ap.ok:
                flag = {fail_flag: False} if include_swe_fields else {}
                return 0.0, {"resolved": False, "error": ap.stderr.strip(), **flag, **patch_extra}, None

    if untracked_files:
        try:
            grade_session.write_files(untracked_files)
        except (OSError, ValueError) as exc:
            return (
                0.0,
                {
                    "resolved": False,
                    "workspace_tampered": True,
                    "error": f"could not apply untracked agent files: {exc}",
                    **patch_extra,
                },
                None,
            )

    if test_patch:
        ap_test = apply_patch_via_stdin(grade_session, test_patch, timeout=15.0)
        if ap_test.infra_error:
            return 0.0, {}, ap_test.infra_error
        if not ap_test.ok:
            flag = {"test_patch_applied": False} if include_swe_fields else {}
            return 0.0, {"resolved": False, "error": ap_test.stderr.strip(), **flag, **patch_extra}, None

    if verify_fn is not None:
        return verify_fn(grade_session)

    def _run_suite(cmds: collections.abc.Sequence[str]) -> tuple[list[bool], str | None]:
        out: list[bool] = []
        for cmd in cmds:
            ok, err = run_verified_test_command(grade_session, cmd, timeout=test_timeout)
            if err is not None:
                return [], err
            out.append(ok)
        return out, None

    f2p, err = _run_suite(fail_to_pass)
    if err is not None:
        return 0.0, {}, err
    p2p, err = _run_suite(pass_to_pass)
    if err is not None:
        return 0.0, {}, err

    resolved = verification_resolved(f2p, p2p, has_f2p=bool(fail_to_pass), has_p2p=bool(pass_to_pass))
    info: dict[str, tp.Any] = {"resolved": resolved, "f2p_passed": sum(f2p), "p2p_passed": sum(p2p)}
    if include_swe_fields:
        info.update(f2p_total=len(f2p), p2p_total=len(p2p), patch=safe_patch, env_error=False)
    return (1.0 if resolved else 0.0), info, None


@register_environment(["swe_repo", "swe"])
class SWERepoEnvironment(SandboxEnvironment):
    """Repository issue-resolution environment with isolated F2P / P2P test verification."""

    def __init__(
        self,
        problem_statement: str = "",
        *,
        files: collections.abc.Mapping[str, bytes | str] | None = None,
        repo_dir: str | None = None,
        repo_archive: str | None = None,
        repo_subdir: str | None = None,
        base_commit: str | None = None,
        bug_patch: str | None = None,
        test_patch: str | None = None,
        fail_to_pass: collections.abc.Sequence[str] = (),
        pass_to_pass: collections.abc.Sequence[str] = (),
        tool_caller: str | None = None,
        tokenizer: tp.Any | None = None,
        max_tool_calls_per_step: int = 5,
        test_timeout: float = 60.0,
        max_steps: int = 12,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str = "kiri",
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        affinity_key: str | int | None = None,
    ):
        cfg = container_config if container_config is not None else ContainerConfig(use_jail="required")
        super().__init__(
            runtime=runtime,
            backend=backend,
            endpoint=endpoint,
            container_config=cfg,
            max_steps=max_steps,
            affinity_key=affinity_key,
        )
        self._problem_statement = problem_statement
        self._initial_files = dict(files) if files is not None else None
        self._repo_dir = repo_dir
        self._repo_archive = repo_archive
        self._repo_subdir = repo_subdir
        self._base_commit = base_commit
        self._bug_patch = bug_patch
        self._test_patch = test_patch
        self._fail_to_pass = list(fail_to_pass)
        self._pass_to_pass = list(pass_to_pass)
        self._parser = create_tool_call_parser(tool_caller, tokenizer=tokenizer)
        self._max_tool_calls_per_step = int(max_tool_calls_per_step)
        self._test_timeout = float(test_timeout)
        self._tools_map = {t.name: t for t in self.build_workspace_tools(enable_bash=True, enable_files=True)}
        self._reset_seed: int | None = None
        self._base_sha: str | None = None
        self._base_tracked_paths: set[str] | None = None
        self._cached_repo_files: dict[str, bytes] | None = None

    _infra_failure_step = staticmethod(unscorable_step)

    def _seed_session_files(self, session: SandboxSession, *, capture_metadata: bool) -> str | None:
        self._cached_repo_files, err = _seed_repo_workspace(
            session,
            repo_archive=self._repo_archive,
            repo_dir=self._repo_dir,
            repo_subdir=self._repo_subdir,
            base_commit=self._base_commit,
            cached_repo_files=self._cached_repo_files,
            initial_files=self._initial_files,
            bug_patch=self._bug_patch,
            require_git=True,
            checkout_existing_git=True,
        )
        if err is not None or not capture_metadata:
            return err
        base_sha, all_paths, err = _capture_base_metadata(session, needs_base=True)
        if err is not None:
            return err
        self._base_sha, self._base_tracked_paths = base_sha, all_paths
        return None

    def _seed_repository(self) -> str | None:
        return self._seed_session_files(self.session, capture_metadata=True)

    def reset(self, seed: int | None = None) -> ResetResult:
        self._reset_seed = seed
        self._base_sha = self._base_tracked_paths = self._cached_repo_files = None
        try:
            self._open_session(seed=seed)
            infra_err = self._seed_repository()
        except SandboxInfraError as exc:
            infra_err = str(exc)
        if infra_err:
            self.close()
            return ResetResult(self._problem_statement, info={"env_error": True, "env_error_message": infra_err})
        return ResetResult(self._problem_statement, info={"tools": list(self._tools_map.keys()), "env_error": False})

    def _grade_repository(self) -> tuple[float, dict[str, tp.Any], str | None]:
        return _grade_swe_in_fresh_session(
            self,
            self.session,
            reset_seed=self._reset_seed,
            base_sha=self._base_sha,
            base_tracked_paths=self._base_tracked_paths,
            test_patch=self._test_patch,
            fail_to_pass=self._fail_to_pass,
            pass_to_pass=self._pass_to_pass,
            test_timeout=self._test_timeout,
            seed_grade_session=lambda s: self._seed_session_files(s, capture_metadata=False),
            include_swe_fields=True,
        )

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        calls = self._parser(action)
        if calls and self._step_count < self._max_steps:
            outputs: list[str] = []
            for tool_name, raw_args in calls[: self._max_tool_calls_per_step]:
                if (tool := self._tools_map.get(tool_name)) is None:
                    outputs.append(f"[{tool_name}]: Error: unknown tool '{tool_name}'.")
                    continue
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError as exc:
                    outputs.append(f"[{tool_name}]: Error parsing arguments: {exc}")
                    continue
                try:
                    out = tool.call(**parsed_args) if isinstance(parsed_args, dict) else tool.call(parsed_args)
                except SandboxInfraError as exc:
                    return self._infra_failure_step(exc)
                except Exception as exc:
                    outputs.append(f"[{tool_name}]: Error executing tool: {exc}")
                    continue
                if out.startswith("Sandbox infrastructure error:"):
                    return self._infra_failure_step(out)
                outputs.append(f"[{tool_name}]: {out}")
            return StepResult(
                observation="\n\n".join(outputs),
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"step": self._step_count, "tool_calls": len(calls), "env_error": False},
            )

        try:
            reward, info, infra_err = self._grade_repository()
        except SandboxInfraError as exc:
            return self._infra_failure_step(exc)
        if infra_err is not None:
            return self._infra_failure_step(infra_err)

        at_limit = self._step_count >= self._max_steps and bool(calls)
        obs = "Issue resolved; all verification tests passed." if reward == 1.0 else "Verification tests failed."
        return StepResult(observation=obs, reward=reward, terminated=not at_limit, truncated=at_limit, info=info)


__all__ = (
    "SWERepoEnvironment",
    "apply_bug_patch_cleanly",
    "clear_repo_archive_cache",
    "seed_repo_archive_files",
)
