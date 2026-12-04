# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared EasyDeL runtime bootstrap, SSRF-safe Git ref resolution, and workflow renderer.

Pure stdlib + PyYAML + ``eyvan.records.WorkloadSetup`` (zero EasyDeL/JAX imports,
zero ``eyvan.sdk`` imports, zero ``os.environ`` knobs). Both the control-plane
workflow renderer and :mod:`eyvan.sdk.client.easydel_setup` share this module.
"""

from __future__ import annotations

import base64
import copy
import json
import re
import shlex
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any
from urllib.parse import urljoin

import yaml

from eyvan.assistant_knowledge.security import (
    DEFAULT_ALLOWED_GIT_HOSTS,
    DnsResolver,
    normalize_git_repository_url,
    scan_python_hooks_secrets,
    scan_workflow_secrets,
    validate_env_var_name,
    validate_git_ref,
    validate_git_repository_url,
    validate_hook_entrypoint,
    validate_python_import,
)
from eyvan.records import WorkloadSetup

__all__ = [
    "ACCELERATORS",
    "DEFAULT_BRANCH",
    "DEFAULT_CONFIG_FILENAME",
    "DEFAULT_LAUNCHER_FILENAME",
    "DEFAULT_REPO",
    "ELARGE_MODULE",
    "HOOK_INVOKE_MODES",
    "HOOK_TARGETS",
    "INSTALL_MODES",
    "SUPPORTED_EXTRA_ELARGE_ARGS",
    "TORCH_CPU_VERSION",
    "EasyDeLSetup",
    "build_easydel_setup",
    "parse_advertised_refs",
    "read_easydel_setup_script",
    "render_elarge_workflow",
    "render_launcher_python",
    "repository_url",
    "requirement_name",
    "resolve_commit",
    "resolve_git_ref",
    "torch_cpu_requirements",
]

DEFAULT_REPO = "erfanzar/EasyDeL"
DEFAULT_BRANCH = "main"
ACCELERATORS: tuple[str, ...] = ("tpu", "cuda", "cpu")
INSTALL_MODES: tuple[str, ...] = ("easydel_setup", "preinstalled", "custom_setup")
HOOK_TARGETS: tuple[str, ...] = (
    "pre_init",
    "register_optimizer",
    "reward_func",
    "env_factory",
    "data_transform",
    "pre_action",
    "post_action",
    "custom_step",
)
HOOK_INVOKE_MODES: tuple[str, ...] = ("call", "factory", "pass_ref")

ELARGE_MODULE = "easydel.scripts.elarge"
DEFAULT_CONFIG_FILENAME = "easydel-workflow.yaml"
DEFAULT_LAUNCHER_FILENAME = "run_easydel_workflow.py"
SUPPORTED_EXTRA_ELARGE_ARGS: frozenset[str] = frozenset({"--dry-run"})

TORCH_CPU_VERSION = "2.8.0"
_TORCH_CPU_PYTHONS = ("3.11", "3.12", "3.13")
_TORCH_CPU_MACHINES = ("x86_64", "aarch64")

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_PYTHON_EXE_RE = re.compile(r"^[A-Za-z0-9_./+-]{1,128}$")
_SAFE_PKG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9._/-]{1,256}$")

_RESOLVE_TIMEOUT_S = 20.0
_MAX_ADVERTISEMENT_BYTES = 16 * 1024 * 1024

RefFetcher = Callable[[str], bytes]


def torch_cpu_requirements() -> list[str]:
    """Return marker-selected CPU-only torch requirements, one per (Python, machine)."""

    requirements: list[str] = []
    for python in _TORCH_CPU_PYTHONS:
        tag = "cp" + python.replace(".", "")
        for machine in _TORCH_CPU_MACHINES:
            url = (
                "https://download.pytorch.org/whl/cpu/"
                f"torch-{TORCH_CPU_VERSION}%2Bcpu-{tag}-{tag}-manylinux_2_28_{machine}.whl"
            )
            requirements.append(
                f'torch @ {url} ; python_version == "{python}" and platform_machine == "{machine}" '
                'and sys_platform == "linux"'
            )
    return requirements


def requirement_name(requirement: str) -> str | None:
    """Return the normalized project name of a requirement string, or ``None`` when absent."""

    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return re.sub(r"[-_.]+", "-", match.group(1)).lower() if match else None


def read_easydel_setup_script() -> str:
    """Read the bundled ``easydel_setup.sh`` package resource without importing ``eyvan.sdk``."""

    return resources.files("eyvan").joinpath("sdk", "client", "easydel_setup.sh").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- git ref resolution


def repository_url(repo: str) -> str:
    """Return the canonical ``https://`` git URL for ``owner/name`` or an ``https://`` URL."""

    return normalize_git_repository_url(repo)


def parse_advertised_refs(body: bytes) -> dict[str, str]:
    """Map ref names to commits from a git smart-HTTP ``info/refs`` advertisement."""

    refs: dict[str, str] = {}
    offset = 0
    while offset < len(body):
        try:
            length = int(body[offset : offset + 4], 16)
        except ValueError as error:
            raise ValueError("the repository did not answer with a git ref advertisement") from error
        if length == 0:  # flush packet
            offset += 4
            continue
        if length < 4 or offset + length > len(body):
            raise ValueError("the repository's ref advertisement is truncated")
        line = body[offset + 4 : offset + length].split(b"\0", 1)[0].rstrip(b"\n").decode("ascii", "replace")
        offset += length
        commit, _, name = line.partition(" ")
        if name and _COMMIT_RE.fullmatch(commit):
            refs[name] = commit
    return refs


class _SsrfSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target against ``https://`` and optional SSRF host/IP policy."""

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] | None,
        resolve_dns: bool,
        resolver: DnsResolver | None,
    ) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts
        self._resolve_dns = resolve_dns
        self._resolver = resolver

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_target = urljoin(req.full_url, newurl)
        if not resolved_target.startswith("https://"):
            raise ValueError(f"{req.full_url} redirected away from https")
        if self._allowed_hosts is not None:
            # Strip query string before repository URL validation.
            base_url = resolved_target.split("?", 1)[0]
            validate_git_repository_url(
                base_url,
                allowed_hosts=self._allowed_hosts,
                resolve_dns=self._resolve_dns,
                resolver=self._resolver,
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved_target)


def _fetch_advertised_refs(
    repository: str,
    *,
    allowed_hosts: Sequence[str] | None = None,
    resolve_dns: bool = False,
    resolver: DnsResolver | None = None,
) -> bytes:
    """Download the ref advertisement of an ``https://`` git repository."""

    if allowed_hosts is not None:
        validate_git_repository_url(
            repository,
            allowed_hosts=allowed_hosts,
            resolve_dns=resolve_dns,
            resolver=resolver,
        )
    url = f"{repository}/info/refs?service=git-upload-pack"
    request = urllib.request.Request(url, headers={"User-Agent": "git/2 eyvan-runtime"})
    opener = urllib.request.build_opener(
        _SsrfSafeRedirectHandler(allowed_hosts=allowed_hosts, resolve_dns=resolve_dns, resolver=resolver)
    )
    try:
        with opener.open(request, timeout=_RESOLVE_TIMEOUT_S) as response:
            final_url = str(response.geturl())
            if not final_url.startswith("https://"):
                raise ValueError(f"{repository} redirected away from https")
            if allowed_hosts is not None:
                validate_git_repository_url(
                    final_url.split("?", 1)[0],
                    allowed_hosts=allowed_hosts,
                    resolve_dns=resolve_dns,
                    resolver=resolver,
                )
            body: bytes = response.read(_MAX_ADVERTISEMENT_BYTES + 1)
    except OSError as error:
        raise ValueError(f"could not list the branches of {repository}: {error}") from error
    if len(body) > _MAX_ADVERTISEMENT_BYTES:
        raise ValueError(f"the ref list of {repository} is larger than {_MAX_ADVERTISEMENT_BYTES} bytes")
    return body


def resolve_commit(
    repository: str,
    ref: str,
    *,
    fetcher: RefFetcher | None = None,
) -> str:
    """Return the commit a branch or tag names now; a full 40-char commit is returned as is."""

    if _COMMIT_RE.fullmatch(ref):
        return ref
    fetch_fn = fetcher or _fetch_advertised_refs
    refs = parse_advertised_refs(fetch_fn(repository))
    names: tuple[str, ...] = (ref, f"{ref}^{{}}") if ref.startswith("refs/") else ()
    # A peeled tag (``^{}``) names the commit; the bare tag may name a tag object.
    names += (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}")
    for name in names:
        if name in refs:
            return refs[name]
    raise ValueError(
        f"{ref!r} is not a branch or tag of {repository}; pass a full 40-character commit to skip the lookup"
    )


def resolve_git_ref(
    repo: str,
    ref: str,
    *,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
    resolve_dns: bool = True,
    resolver: DnsResolver | None = None,
    fetcher: RefFetcher | None = None,
) -> tuple[str, str]:
    """SSRF-safe resolution of ``(repo, ref)`` to ``(canonical_https_url, 40_char_commit)``."""

    validated_ref = validate_git_ref(ref)
    url = validate_git_repository_url(
        repo,
        allowed_hosts=allowed_hosts,
        resolve_dns=resolve_dns,
        resolver=resolver,
    )
    if _COMMIT_RE.fullmatch(validated_ref):
        return url, validated_ref

    def _safe_fetch(target_url: str) -> bytes:
        if fetcher is not None:
            return fetcher(target_url)
        return _fetch_advertised_refs(
            target_url,
            allowed_hosts=allowed_hosts,
            resolve_dns=resolve_dns,
            resolver=resolver,
        )

    commit = resolve_commit(url, validated_ref, fetcher=_safe_fetch)
    return url, commit


# --------------------------------------------------------------------------- EasyDeLSetup


@dataclass(frozen=True, slots=True)
class EasyDeLSetup:
    """Install EasyDeL on every host of a job, before it starts.

    ``branch`` is a branch, tag or full commit of ``repo`` (``owner/name`` on
    GitHub, or an ``https://`` git URL). It is resolved to one commit when the
    job is submitted, so every host installs the same code and a host's cached
    install is reused only while that commit is the one asked for. Both the
    monorepo layout (``libs/easydel``, ``libs/eformer``, ...) and a single
    package at the repository root are handled.

    ``accelerator`` picks the hardware extra (``tpu``, ``cuda`` or ``cpu`` for
    none). Whenever EasyDeL's ``pyproject.toml`` declares them, the ``rl``,
    ``mm``, ``torch`` and ``profile`` extras are also included automatically by
    default (skipping ``torch`` when ``cuda`` already provides or conflicts with
    it). ``torch_cpu`` additionally installs CPU-only torch when the checked-out
    repository does not already include ``torch``.
    """

    branch: str = DEFAULT_BRANCH
    repo: str = DEFAULT_REPO
    accelerator: str = "tpu"
    torch_cpu: bool = False

    def __post_init__(self) -> None:
        repository_url(self.repo)
        validate_git_ref(self.branch)
        if self.accelerator not in ACCELERATORS:
            raise ValueError(f"accelerator must be one of {', '.join(ACCELERATORS)}")
        if not isinstance(self.torch_cpu, bool):
            raise ValueError("torch_cpu must be True or False")

    @property
    def repository_url(self) -> str:
        """The ``https://`` git URL the hosts clone."""

        return repository_url(self.repo)

    def to_workload_setup(
        self,
        *,
        commit: str | None = None,
        fetcher: RefFetcher | None = None,
        allowed_hosts: Sequence[str] | None = None,
        resolve_dns: bool = False,
        resolver: DnsResolver | None = None,
    ) -> WorkloadSetup:
        """Resolve ``branch`` and return the setup step every host runs."""

        if allowed_hosts is not None:
            repository = validate_git_repository_url(
                self.repo,
                allowed_hosts=allowed_hosts,
                resolve_dns=resolve_dns,
                resolver=resolver,
            )
        else:
            repository = self.repository_url

        if commit is not None:
            if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
                raise ValueError(f"resolved commit {commit!r} must be a 40-character hex SHA")
            resolved = commit
        elif allowed_hosts is not None:
            _, resolved = resolve_git_ref(
                repository,
                self.branch,
                allowed_hosts=allowed_hosts,
                resolve_dns=resolve_dns,
                resolver=resolver,
                fetcher=fetcher,
            )
        else:
            resolved = resolve_commit(repository, self.branch, fetcher=fetcher)

        args: tuple[str, ...] = ("--repo", repository, "--ref", resolved, "--accelerator", self.accelerator)
        if self.torch_cpu:
            args += ("--torch-cpu",)
        return WorkloadSetup(script=read_easydel_setup_script(), args=args)


def _infer_accelerator(runtime_accel: str, hardware: Mapping[str, Any] | None) -> str:
    if runtime_accel in ACCELERATORS:
        return runtime_accel
    if runtime_accel != "auto":
        raise ValueError(f"accelerator must be 'auto' or one of {', '.join(ACCELERATORS)}; got {runtime_accel!r}")
    if isinstance(hardware, Mapping):
        shape = str(hardware.get("shape") or "").strip().lower()
        if any(tag in shape for tag in ("h100", "h200", "a100", "l4", "b200", "gpu", "cuda", "a2-", "a3-", "g2-")):
            return "cuda"
        if shape.startswith(("v4-", "v5", "v6", "tpu")):
            return "tpu"
        if "cpu" in shape:
            return "cpu"
    return "tpu"


def build_easydel_setup(
    runtime: Mapping[str, Any] | None = None,
    *,
    hardware: Mapping[str, Any] | None = None,
    allowed_git_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
    resolve_refs: bool = False,
    resolve_dns: bool = False,
    resolver: DnsResolver | None = None,
    fetcher: RefFetcher | None = None,
) -> tuple[WorkloadSetup | None, dict[str, Any]]:
    """Build a :class:`WorkloadSetup` and human-readable summary from a workflow runtime mapping."""

    rt = dict(runtime) if isinstance(runtime, Mapping) else {}
    install_mode = str(rt.get("install_mode", "easydel_setup"))
    if install_mode not in INSTALL_MODES:
        raise ValueError(f"install_mode must be one of {', '.join(INSTALL_MODES)}; got {install_mode!r}")

    if install_mode == "preinstalled":
        return None, {
            "install_mode": "preinstalled",
            "accelerator": _infer_accelerator(str(rt.get("accelerator", "auto")), hardware),
            "torch_cpu": bool(rt.get("torch_cpu", True)),
        }

    if install_mode == "custom_setup":
        custom_script = rt.get("custom_setup_script")
        if not isinstance(custom_script, str) or not custom_script.strip():
            raise ValueError("custom_setup_script is required when install_mode='custom_setup'")
        return WorkloadSetup(script=custom_script), {
            "install_mode": "custom_setup",
            "script_bytes": len(custom_script.encode("utf-8")),
        }

    repo = str(rt.get("repo") or DEFAULT_REPO)
    ref = str(rt.get("ref") or DEFAULT_BRANCH)
    pin_ref = bool(rt.get("pin_ref", True))
    accelerator = _infer_accelerator(str(rt.get("accelerator", "auto")), hardware)
    torch_cpu = bool(rt.get("torch_cpu", True))
    explicit_commit = rt.get("resolved_commit")

    repo_url = validate_git_repository_url(
        repo,
        allowed_hosts=allowed_git_hosts,
        resolve_dns=resolve_dns,
        resolver=resolver,
    )
    validate_git_ref(ref)

    resolved_commit: str | None = None
    if isinstance(explicit_commit, str) and explicit_commit.strip():
        candidate = explicit_commit.strip()
        if not _COMMIT_RE.fullmatch(candidate):
            raise ValueError(f"runtime.resolved_commit {candidate!r} must be a 40-character lowercase hex SHA")
        resolved_commit = candidate
    elif _COMMIT_RE.fullmatch(ref):
        resolved_commit = ref
    elif resolve_refs:
        _, resolved_commit = resolve_git_ref(
            repo_url,
            ref,
            allowed_hosts=allowed_git_hosts,
            resolve_dns=resolve_dns,
            resolver=resolver,
            fetcher=fetcher,
        )

    setup: WorkloadSetup | None = None
    if resolved_commit is not None:
        setup = EasyDeLSetup(
            branch=ref,
            repo=repo_url,
            accelerator=accelerator,
            torch_cpu=torch_cpu,
        ).to_workload_setup(commit=resolved_commit)

    summary: dict[str, Any] = {
        "install_mode": "easydel_setup",
        "repo": repo,
        "repository_url": repo_url,
        "ref": ref,
        "pin_ref": pin_ref,
        "resolved_commit": resolved_commit,
        "accelerator": accelerator,
        "torch_cpu": torch_cpu,
    }
    return setup, summary


# --------------------------------------------------------------------------- extra packages & launcher


def _base64_write_snippet(path: str, content: str) -> str:
    """Emit a shell-injection-proof, heredoc-spoof-proof base64 file write."""

    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    wrapped = "\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76))
    return f"base64 -d <<'EOF' > {shlex.quote(path)}\n{wrapped}\nEOF"


def _validate_filename(name: str, *, label: str) -> str:
    if not isinstance(name, str) or not _SAFE_FILENAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"{label} {name!r} must be a simple filename (no path separators or traversal)")
    return name


def _validate_python_executable(exe: str) -> str:
    if not isinstance(exe, str) or not _SAFE_PYTHON_EXE_RE.fullmatch(exe) or exe.startswith("-"):
        raise ValueError(f"python_executable {exe!r} contains disallowed characters")
    return exe


def _normalize_extra_packages(
    raw_packages: Sequence[Mapping[str, Any]] | None,
    *,
    allowed_git_hosts: Sequence[str],
    resolve_refs: bool,
    resolve_dns: bool,
    resolver: DnsResolver | None,
    fetcher: RefFetcher | None,
    secret_mounts: Mapping[str, str] | None,
    warnings: list[str],
) -> list[dict[str, Any]]:
    if not raw_packages:
        return []
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_packages):
        if not isinstance(raw, Mapping):
            raise ValueError(f"extra_packages[{idx}] must be a mapping")
        pkg_id = str(raw.get("id") or f"pkg_{idx}")
        if not _SAFE_PKG_ID_RE.fullmatch(pkg_id):
            raise ValueError(f"extra_packages[{idx}].id {pkg_id!r} must match [A-Za-z0-9][A-Za-z0-9._-]*")
        if pkg_id in seen_ids:
            raise ValueError(f"duplicate extra_packages id {pkg_id!r}")
        seen_ids.add(pkg_id)

        kind = str(raw.get("kind") or "git")
        if kind not in {"git", "pypi"}:
            raise ValueError(f"extra_packages[{idx}].kind must be 'git' or 'pypi', got {kind!r}")
        no_deps = bool(raw.get("no_deps", False))
        editable = bool(raw.get("editable", False))
        label = str(raw.get("label") or pkg_id)

        if kind == "pypi":
            package_spec = raw.get("package_spec")
            if not isinstance(package_spec, str) or not package_spec.strip():
                raise ValueError(f"extra_packages[{idx}].package_spec is required for kind='pypi'")
            spec_clean = package_spec.strip()
            if any(ch in spec_clean for ch in ("\x00", "\n", "\r")) or spec_clean.startswith("-"):
                raise ValueError(f"extra_packages[{idx}].package_spec {spec_clean!r} is invalid")
            normalized.append(
                {
                    "id": pkg_id,
                    "kind": "pypi",
                    "label": label,
                    "package_spec": spec_clean,
                    "no_deps": no_deps,
                    "editable": False,
                }
            )
            continue

        repo = raw.get("repo")
        if not isinstance(repo, str) or not repo.strip():
            raise ValueError(f"extra_packages[{idx}].repo is required for kind='git'")
        repo_url = validate_git_repository_url(
            repo.strip(),
            allowed_hosts=allowed_git_hosts,
            resolve_dns=resolve_dns,
            resolver=resolver,
        )
        ref = str(raw.get("ref") or DEFAULT_BRANCH)
        validate_git_ref(ref)

        explicit_commit = raw.get("resolved_commit")
        resolved_commit: str | None = None
        if isinstance(explicit_commit, str) and explicit_commit.strip():
            candidate = explicit_commit.strip()
            if not _COMMIT_RE.fullmatch(candidate):
                raise ValueError(f"extra_packages[{idx}].resolved_commit {candidate!r} must be a 40-char hex SHA")
            resolved_commit = candidate
        elif _COMMIT_RE.fullmatch(ref):
            resolved_commit = ref
        elif resolve_refs:
            _, resolved_commit = resolve_git_ref(
                repo_url,
                ref,
                allowed_hosts=allowed_git_hosts,
                resolve_dns=resolve_dns,
                resolver=resolver,
                fetcher=fetcher,
            )

        subdir_raw = raw.get("subdirectory")
        subdir: str | None = None
        if subdir_raw is not None and str(subdir_raw).strip():
            candidate_sub = str(subdir_raw).strip().strip("/")
            if (
                not _SAFE_SUBDIR_RE.fullmatch(candidate_sub)
                or candidate_sub.startswith("/")
                or ".." in candidate_sub.split("/")
            ):
                raise ValueError(f"extra_packages[{idx}].subdirectory {subdir_raw!r} is not a safe relative path")
            subdir = candidate_sub

        raw_extras = raw.get("extras") or ()
        if isinstance(raw_extras, str) or not isinstance(raw_extras, Sequence):
            raise ValueError(f"extra_packages[{idx}].extras must be a sequence of extra names")
        extras: list[str] = []
        for extra in raw_extras:
            extra_str = str(extra).strip()
            if not _SAFE_EXTRA_RE.fullmatch(extra_str):
                raise ValueError(f"extra_packages[{idx}].extras entry {extra!r} is invalid")
            extras.append(extra_str)

        auth_mount_raw = raw.get("auth_secret_mount")
        auth_secret_mount: str | None = None
        if auth_mount_raw is not None and str(auth_mount_raw).strip():
            auth_secret_mount = validate_env_var_name(str(auth_mount_raw).strip())
            if secret_mounts is not None and auth_secret_mount not in secret_mounts:
                warnings.append(
                    f"extra_packages[{idx}] ({pkg_id}) references auth_secret_mount={auth_secret_mount!r}, "
                    "which is not present in secret_mounts."
                )

        normalized.append(
            {
                "id": pkg_id,
                "kind": "git",
                "label": label,
                "repo": repo.strip(),
                "repository_url": repo_url,
                "ref": ref,
                "resolved_commit": resolved_commit,
                "subdirectory": subdir,
                "extras": extras,
                "no_deps": no_deps,
                "editable": editable,
                "auth_secret_mount": auth_secret_mount,
            }
        )
    return normalized


_EXTRA_PACKAGES_PREAMBLE = r"""
_eyvan_find_cache_root() {
  if [ -n "${EYVAN_RUNTIME_ENV_DIR:-}" ]; then
    _base="$(basename "$EYVAN_RUNTIME_ENV_DIR")"
    _parent="$(dirname "$EYVAN_RUNTIME_ENV_DIR")"
    if [ "$_base" = "runtime-envs" ] && [ -w "$_parent" ]; then
      printf '%s\n' "$_parent"
      return 0
    fi
  fi
  if [ -d "/var/lib/eyvan" ] && [ -w "/var/lib/eyvan" ]; then
    printf '%s\n' "/var/lib/eyvan"
    return 0
  fi
  if [ -n "${HOME:-}" ] && mkdir -p "${HOME}/.eyvan" 2>/dev/null; then
    printf '%s\n' "${HOME}/.eyvan"
    return 0
  fi
  return 1
}

_eyvan_pip_install() {
  _py="$1"
  shift
  if command -v uv >/dev/null 2>&1; then
    env -u EYVAN_JAX_MULTIHOST uv pip install --python "$_py" "$@"
  else
    env -u EYVAN_JAX_MULTIHOST "$_py" -m pip install "$@"
  fi
}

_eyvan_install_git_pkg() {
  _py="$1"; _pkg_id="$2"; _repo_url="$3"; _target_ref="$4"
  _subdir="$5"; _extras="$6"; _no_deps="$7"; _editable="$8"; _auth_env="$9"
  _pkg_work="$(mktemp -d "${TMPDIR:-/tmp}/eyvan-pkg.XXXXXX")"
  _askpass=""
  _cleanup_pkg() {
    [ -n "$_askpass" ] && rm -f "$_askpass"
    rm -rf "$_pkg_work"
  }
  trap _cleanup_pkg RETURN
  _git_env=(GIT_TERMINAL_PROMPT=0)
  if [ -n "$_auth_env" ]; then
    _askpass="$_pkg_work/git-askpass.sh"
    cat <<'ASKPASS_EOF' > "$_askpass"
#!/usr/bin/env sh
case "$1" in
  *Username*) printf '%s\n' "x-access-token" ;;
  *) printenv "$EYVAN_PKG_AUTH_ENV" 2>/dev/null || true ;;
esac
ASKPASS_EOF
    chmod 700 "$_askpass"
    _git_env+=(GIT_ASKPASS="$_askpass" EYVAN_PKG_AUTH_ENV="$_auth_env")
  fi
  if [ "$_editable" = "1" ]; then
    _checkout_dir=".eyvan-packages/${_pkg_id}"
    rm -rf "$_checkout_dir"
    mkdir -p ".eyvan-packages"
  else
    _checkout_dir="$_pkg_work/src"
  fi
  _used_mirror=0
  if [ -z "$_auth_env" ] && _cache_root="$(_eyvan_find_cache_root)"; then
    _mirror_root="$_cache_root/git-mirrors"
    if mkdir -p "$_mirror_root" 2>/dev/null; then
      _hash_py='import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode("utf-8")).hexdigest()[:24])'
      _repo_hash="$(env -u EYVAN_JAX_MULTIHOST "$_py" -I -c "$_hash_py" "$_repo_url")"
      _mirror="$_mirror_root/${_repo_hash}.git"
      if [ ! -f "$_mirror/HEAD" ]; then
        rm -rf "$_mirror"
        git init -q --bare "$_mirror"
        git -C "$_mirror" remote add origin "$_repo_url"
      fi
      _refspecs="+refs/heads/*:refs/heads/*"
      _tagspecs="+refs/tags/*:refs/tags/*"
      if env "${_git_env[@]}" git -C "$_mirror" fetch -q --no-tags origin "$_target_ref" 2>/dev/null \
         || env "${_git_env[@]}" git -C "$_mirror" fetch -q --no-tags origin "$_refspecs" "$_tagspecs" 2>/dev/null; then
        if git -C "$_mirror" cat-file -e "${_target_ref}^{commit}" 2>/dev/null \
           || git -C "$_mirror" rev-parse --verify "refs/heads/${_target_ref}^{commit}" >/dev/null 2>&1 \
           || git -C "$_mirror" rev-parse --verify "refs/tags/${_target_ref}^{commit}" >/dev/null 2>&1; then
          _resolved="$(git -C "$_mirror" rev-parse --verify "${_target_ref}^{commit}" 2>/dev/null \
            || git -C "$_mirror" rev-parse --verify "refs/heads/${_target_ref}^{commit}" 2>/dev/null \
            || git -C "$_mirror" rev-parse --verify "refs/tags/${_target_ref}^{commit}")"
          git init -q "$_checkout_dir"
          printf '%s/objects\n' "$_mirror" > "$_checkout_dir/.git/objects/info/alternates"
          git -C "$_checkout_dir" -c advice.detachedHead=false checkout -q --detach "$_resolved"
          _used_mirror=1
        fi
      fi
    fi
  fi
  if [ "$_used_mirror" = "0" ]; then
    git init -q "$_checkout_dir"
    git -C "$_checkout_dir" remote add origin "$_repo_url"
    if ! env "${_git_env[@]}" git -C "$_checkout_dir" fetch -q --depth 1 origin "$_target_ref" 2>/dev/null; then
      env "${_git_env[@]}" git -C "$_checkout_dir" fetch -q origin
    fi
    git -C "$_checkout_dir" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD 2>/dev/null \
      || git -C "$_checkout_dir" -c advice.detachedHead=false checkout -q --detach "$_target_ref"
  fi
  _target="$_checkout_dir"
  if [ -n "$_subdir" ]; then
    _target="${_target}/${_subdir}"
  fi
  if [ -n "$_extras" ]; then
    _target="${_target}[${_extras}]"
  fi
  _pip_args=()
  [ "$_no_deps" = "1" ] && _pip_args+=(--no-deps)
  if [ "$_editable" = "1" ]; then
    _pip_args+=(-e "$_target")
  else
    _pip_args+=("$_target")
  fi
  _eyvan_pip_install "$_py" "${_pip_args[@]}"
}
""".strip()


def _render_extra_packages_shell(packages: Sequence[Mapping[str, Any]], *, python_executable: str) -> str:
    if not packages:
        return ""
    lines = [_EXTRA_PACKAGES_PREAMBLE]
    py_q = shlex.quote(python_executable)
    for pkg in packages:
        if pkg["kind"] == "pypi":
            args = ["--no-deps"] if pkg["no_deps"] else []
            args.append(pkg["package_spec"])
            quoted_args = " ".join(shlex.quote(arg) for arg in args)
            lines.append(f"_eyvan_pip_install {py_q} {quoted_args}")
        else:
            target_ref = pkg.get("resolved_commit") or pkg["ref"]
            extras_csv = ",".join(pkg.get("extras") or ())
            call = " ".join(
                [
                    "_eyvan_install_git_pkg",
                    py_q,
                    shlex.quote(pkg["id"]),
                    shlex.quote(pkg["repository_url"]),
                    shlex.quote(target_ref),
                    shlex.quote(pkg.get("subdirectory") or ""),
                    shlex.quote(extras_csv),
                    "1" if pkg.get("no_deps") else "0",
                    "1" if pkg.get("editable") else "0",
                    shlex.quote(pkg.get("auth_secret_mount") or ""),
                ]
            )
            lines.append(call)
    return "\n".join(lines)


def _normalize_hooks(raw_hooks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if not raw_hooks:
        return []
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_hooks):
        if not isinstance(raw, Mapping):
            raise ValueError(f"python_hooks[{idx}] must be a mapping")
        hook_id = str(raw.get("id") or f"hook_{idx}")
        if not _SAFE_PKG_ID_RE.fullmatch(hook_id):
            raise ValueError(f"python_hooks[{idx}].id {hook_id!r} is invalid")
        if hook_id in seen_ids:
            raise ValueError(f"duplicate python_hooks id {hook_id!r}")
        seen_ids.add(hook_id)

        target = str(raw.get("target") or "")
        if target not in HOOK_TARGETS:
            raise ValueError(f"python_hooks[{idx}].target must be one of {', '.join(HOOK_TARGETS)}; got {target!r}")
        entrypoint = str(raw.get("entrypoint") or "")
        validate_hook_entrypoint(entrypoint)
        invoke_mode = str(raw.get("invoke_mode") or "call")
        if invoke_mode not in HOOK_INVOKE_MODES:
            raise ValueError(
                f"python_hooks[{idx}].invoke_mode must be one of {', '.join(HOOK_INVOKE_MODES)}; got {invoke_mode!r}"
            )
        raw_inputs = raw.get("inputs")
        if raw_inputs is None:
            inputs: dict[str, Any] = {}
        elif isinstance(raw_inputs, Mapping):
            try:
                inputs = json.loads(json.dumps(dict(raw_inputs)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"python_hooks[{idx}].inputs must be JSON-serializable: {exc}") from exc
        else:
            raise ValueError(f"python_hooks[{idx}].inputs must be a mapping")

        secret_findings = scan_python_hooks_secrets([raw])
        if secret_findings:
            raise ValueError(secret_findings[0]["message"])

        normalized.append(
            {
                "id": hook_id,
                "label": str(raw.get("label") or hook_id),
                "target": target,
                "entrypoint": entrypoint,
                "invoke_mode": invoke_mode,
                "inputs": inputs,
                "enabled": bool(raw.get("enabled", True)),
            }
        )
    return normalized


def render_launcher_python(
    *,
    config_filename: str,
    python_imports: Sequence[str],
    python_hooks: Sequence[Mapping[str, Any]],
) -> str:
    """Generate a clean, readable, ``eval``/``exec``-free Python launcher for EasyDeL workflows.

    The launcher runs on the worker (where EasyDeL is installed):
    1. Imports every validated dotted module in ``python_imports``.
    2. Runs ``pre_init`` hooks via ``importlib.import_module`` + ``getattr``.
    3. Resolves ``register_optimizer``, ``reward_func``, ``env_factory``, and
       ``data_transform`` hooks (``call`` / ``factory`` / ``pass_ref`` via ``functools.partial``).
    4. Loads ``eLargeModel.from_yaml(CONFIG_PATH)``, binds resolved callables, runs
       ``pre_action`` hooks, executes ordered ``actions`` (including ``custom_step`` hooks),
       and runs ``post_action`` hooks.
    """

    validated_imports = [validate_python_import(mod) for mod in python_imports]
    enabled_hooks = [
        {
            "id": h["id"],
            "label": h["label"],
            "target": h["target"],
            "entrypoint": h["entrypoint"],
            "invoke_mode": h["invoke_mode"],
            "inputs": h["inputs"],
        }
        for h in _normalize_hooks(python_hooks)
        if h["enabled"]
    ]

    imports_json = json.dumps(validated_imports, indent=2, ensure_ascii=False)
    hooks_json = json.dumps(enabled_hooks, indent=2, sort_keys=True, ensure_ascii=False)

    return f'''#!/usr/bin/env python3
"""Auto-generated Eyvan EasyDeL workflow launcher (zero eval/exec)."""

from __future__ import annotations

import argparse
import functools
import importlib
import json
from typing import Any

import yaml

CONFIG_PATH: str = {json.dumps(config_filename)}
PYTHON_IMPORTS: list[str] = json.loads({json.dumps(imports_json)})
PYTHON_HOOKS: list[dict[str, Any]] = json.loads({json.dumps(hooks_json)})


def _resolve_callable(entrypoint: str) -> Any:
    """Resolve ``dotted.module:attr.path`` strictly via ``importlib.import_module`` and ``getattr``."""

    module_path, attr_path = entrypoint.split(":", 1)
    obj: Any = importlib.import_module(module_path)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _resolve_hook(hook: dict[str, Any]) -> Any:
    fn = _resolve_callable(hook["entrypoint"])
    inputs: dict[str, Any] = dict(hook.get("inputs") or {{}})
    mode = hook.get("invoke_mode", "call")
    if mode in ("call", "factory"):
        return fn(**inputs)
    if mode == "pass_ref":
        return functools.partial(fn, **inputs) if inputs else fn
    raise ValueError(f"Unsupported hook invoke_mode: {{mode!r}}")


def _invoke_stage_hook(hook: dict[str, Any], *positional: Any) -> Any:
    fn = _resolve_callable(hook["entrypoint"])
    inputs: dict[str, Any] = dict(hook.get("inputs") or {{}})
    mode = hook.get("invoke_mode", "call")
    if mode == "pass_ref":
        bound = functools.partial(fn, **inputs) if inputs else fn
        return bound(*positional)
    return fn(*positional, **inputs)


def _compose_transforms(transforms: list[Any], existing: Any | None = None) -> Any:
    chain = ([existing] if callable(existing) else []) + list(transforms)
    if len(chain) == 1:
        return chain[0]

    def _composed(example: Any) -> Any:
        current = example
        for fn in chain:
            current = fn(current)
        return current

    return _composed


def _hooks_for(target: str) -> list[dict[str, Any]]:
    return [hook for hook in PYTHON_HOOKS if hook.get("target") == target]


def main(argv: list[str] | None = None) -> list[tuple[str, Any]]:
    parser = argparse.ArgumentParser(description="Run an Eyvan EasyDeL workflow with Python extensions.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved workflow plan without executing.")
    args = parser.parse_args(argv)

    # 1. Side-effect module imports (registers custom optimizers, models, trainers, parsers).
    for module_name in PYTHON_IMPORTS:
        importlib.import_module(module_name)

    if args.dry_run:
        print(
            json.dumps(
                {{
                    "config_path": CONFIG_PATH,
                    "python_imports": PYTHON_IMPORTS,
                    "hooks": [{{k: h[k] for k in ("id", "target", "entrypoint", "invoke_mode")}} for h in PYTHON_HOOKS],
                }},
                indent=2,
            )
        )
        return []

    # 2. Pre-initialization hooks.
    for hook in _hooks_for("pre_init"):
        _resolve_hook(hook)

    # 3. Resolve optimizer, reward, environment, and data-transform bindings.
    override_optimizer: str | None = None
    for hook in _hooks_for("register_optimizer"):
        opt_result = _resolve_hook(hook)
        if isinstance(opt_result, str) and opt_result.strip():
            override_optimizer = opt_result.strip()

    reward_funcs = [_resolve_hook(hook) for hook in _hooks_for("reward_func")]
    env_factories = [_resolve_hook(hook) for hook in _hooks_for("env_factory")]
    data_transforms = [_resolve_hook(hook) for hook in _hooks_for("data_transform")]

    # 4. Load eLargeModel from YAML and bind resolved callables.
    from easydel.infra import eLargeModel
    from easydel.scripts.elarge import _extract_config_and_actions, _parse_action, _run_action

    with open(CONFIG_PATH, encoding="utf-8") as handle:
        doc = yaml.safe_load(handle) or {{}}
    _, actions = _extract_config_and_actions(doc)
    elm = eLargeModel.from_yaml(CONFIG_PATH)

    if override_optimizer is not None:
        elm.config.setdefault("trainer", {{}})["optimizer"] = override_optimizer

    train_kwargs: dict[str, Any] = {{}}
    if reward_funcs:
        train_kwargs["reward_funcs"] = reward_funcs[0] if len(reward_funcs) == 1 else reward_funcs
    if env_factories:
        train_kwargs["env_factory"] = env_factories[-1]
    if data_transforms:
        informs = (elm.config.get("mixture") or {{}}).get("informs")
        if isinstance(informs, list) and informs:
            for inform in informs:
                if isinstance(inform, dict):
                    inform["format_callback"] = _compose_transforms(
                        data_transforms,
                        existing=inform.get("format_callback"),
                    )
        else:
            train_kwargs["formatting_func"] = _compose_transforms(data_transforms)

    # 5. Pre-action hooks.
    for hook in _hooks_for("pre_action"):
        _invoke_stage_hook(hook, elm)

    # 6. Execute ordered actions and custom steps.
    custom_steps = _hooks_for("custom_step")
    custom_steps_by_id = {{hook["id"]: hook for hook in custom_steps}}
    executed_custom_ids: set[str] = set()
    results: list[tuple[str, Any]] = []

    for item in actions:
        action_name, action_value = _parse_action(item)
        normalized_action = action_name.strip().lower().replace("-", "_")
        if normalized_action == "train":
            results.append(("train", elm.train(**train_kwargs)))
        elif normalized_action == "custom_step":
            step_id: str | None = None
            if isinstance(action_value, str) and action_value.strip():
                step_id = action_value.strip()
            elif isinstance(action_value, dict) and isinstance(action_value.get("id"), str):
                step_id = action_value["id"].strip()
            if step_id is not None:
                hook = custom_steps_by_id.get(step_id)
                if hook is None:
                    raise SystemExit(f"Unknown custom_step hook id: {{step_id!r}}")
                executed_custom_ids.add(step_id)
                results.append((f"custom_step:{{step_id}}", _invoke_stage_hook(hook, elm, results)))
            else:
                for hook in custom_steps:
                    if hook["id"] not in executed_custom_ids:
                        executed_custom_ids.add(hook["id"])
                        results.append((f"custom_step:{{hook['id']}}", _invoke_stage_hook(hook, elm, results)))
        else:
            results.append((normalized_action, _run_action(elm, action_name, action_value)))

    for hook in custom_steps:
        if hook["id"] not in executed_custom_ids:
            executed_custom_ids.add(hook["id"])
            results.append((f"custom_step:{{hook['id']}}", _invoke_stage_hook(hook, elm, results)))

    # 7. Post-action hooks.
    for hook in _hooks_for("post_action"):
        _invoke_stage_hook(hook, elm, results)

    return results


if __name__ == "__main__":
    main()
'''


def _has_train_action(actions: Sequence[Any]) -> bool:
    for item in actions:
        if isinstance(item, str) and item.strip().lower() == "train":
            return True
        if isinstance(item, Mapping) and "train" in item:
            return True
    return False


def _eval_action_dicts(actions: Sequence[Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for item in actions:
        if isinstance(item, dict):
            eval_val = item.get("eval")
            if isinstance(eval_val, dict):
                found.append(eval_val)
    return found


def _inject_tracking(
    doc: dict[str, Any],
    *,
    tracking: Mapping[str, Any] | None,
    workflow_meta: Mapping[str, Any] | None,
) -> dict[str, str]:
    tracking_env: dict[str, str] = {}
    meta = dict(workflow_meta) if isinstance(workflow_meta, Mapping) else {}
    if meta.get("workflow_id"):
        tracking_env["EYVAN_WORKFLOW_ID"] = str(meta["workflow_id"])
    if meta.get("version") is not None:
        tracking_env["EYVAN_WORKFLOW_VERSION"] = str(meta["version"])
    if meta.get("launch_id"):
        tracking_env["EYVAN_WORKFLOW_LAUNCH_ID"] = str(meta["launch_id"])

    cfg_root = next((doc[k] for k in ("config", "elarge_model", "elm") if isinstance(doc.get(k), dict)), doc)
    trainer = cfg_root.get("trainer")
    eval_section = cfg_root.get("eval")
    raw_actions = doc.get("actions")
    eval_actions = _eval_action_dicts(raw_actions) if isinstance(raw_actions, list) else []

    if not isinstance(tracking, Mapping) or not tracking.get("auto_link_eyvan_track", True):
        # Even when auto-linking is disabled, never allow a shared workflow author to spoof
        # another launcher's eyvan_track_owner when tracking is explicitly configured in YAML.
        if meta.get("owner"):
            owner_str = str(meta["owner"])
            if isinstance(trainer, dict) and ("eyvan_track_owner" in trainer or bool(trainer.get("use_eyvan_track"))):
                trainer["eyvan_track_owner"] = owner_str
            if isinstance(eval_section, dict) and (
                "eyvan_track_owner" in eval_section or bool(eval_section.get("use_eyvan_track"))
            ):
                eval_section["eyvan_track_owner"] = owner_str
            for eval_act in eval_actions:
                if "eyvan_track_owner" in eval_act or bool(eval_act.get("use_eyvan_track")):
                    eval_act["eyvan_track_owner"] = owner_str
        return tracking_env

    if not isinstance(raw_actions, list):
        return tracking_env

    launch_name = meta.get("launch_name") or meta.get("name")
    run_group = tracking.get("run_group") or meta.get("workflow_id")
    vis = tracking.get("run_visibility") or meta.get("visibility")

    def _apply_track_fields(target: dict[str, Any], *, include_progress: bool) -> None:
        target.setdefault("use_eyvan_track", True)
        if include_progress:
            target.setdefault("eyvan_report_progress", bool(tracking.get("report_progress", True)))
        if launch_name:
            target.setdefault("eyvan_track_name", str(launch_name))
        if run_group:
            target.setdefault("eyvan_track_group", str(run_group))
        if tracking.get("experiment_id"):
            target.setdefault("eyvan_track_experiment", str(tracking["experiment_id"]))
        if meta.get("owner"):
            target["eyvan_track_owner"] = str(meta["owner"])
        if vis:
            target.setdefault("eyvan_track_visibility", str(vis))

        existing_tags = list(target.get("eyvan_track_tags") or [])
        extra_tags = [str(tag) for tag in (tracking.get("run_tags") or ())]
        if meta.get("workflow_id"):
            extra_tags.append(f"workflow:{meta['workflow_id']}")
        if meta.get("version") is not None:
            extra_tags.append(f"workflow_v:{meta['version']}")
        merged_tags = list(dict.fromkeys([*existing_tags, *extra_tags]))
        if merged_tags:
            target["eyvan_track_tags"] = merged_tags

    if _has_train_action(raw_actions) and isinstance(trainer, dict):
        _apply_track_fields(trainer, include_progress=True)

    for eval_act in eval_actions:
        _apply_track_fields(eval_act, include_progress=False)

    if isinstance(eval_section, dict) and meta.get("owner") and (
        "eyvan_track_owner" in eval_section or bool(eval_section.get("use_eyvan_track"))
    ):
        eval_section["eyvan_track_owner"] = str(meta["owner"])

    return tracking_env


def render_elarge_workflow(
    elarge_config: Mapping[str, Any] | str,
    *,
    runtime: Mapping[str, Any] | None = None,
    tracking: Mapping[str, Any] | None = None,
    hardware: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
    secret_mounts: Mapping[str, str] | None = None,
    workflow_meta: Mapping[str, Any] | None = None,
    allowed_git_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
    resolve_refs: bool = False,
    resolve_dns: bool = False,
    resolver: DnsResolver | None = None,
    fetcher: RefFetcher | None = None,
) -> dict[str, Any]:
    """Deterministically compile an EasyDeL ``eLarge`` workflow into runnable artifacts.

    Emits ``easydel-workflow.yaml`` (and ``run_easydel_workflow.py`` when Python imports or
    hooks are present) via base64 so no YAML content can break shell quoting or spoof
    heredoc sentinels. Installs ``extra_packages`` cleanly after ``easydel_setup.sh``.

    Returns:
        ``{yaml, launcher_python, command, setup, setup_summary, dependencies, tracking_env, warnings}``.
    """

    if isinstance(elarge_config, str):
        parsed = yaml.safe_load(elarge_config)
        if not isinstance(parsed, dict):
            raise ValueError("elarge_config YAML must parse to a mapping")
        doc = copy.deepcopy(parsed)
    elif isinstance(elarge_config, Mapping):
        doc = copy.deepcopy(dict(elarge_config))
    else:
        raise TypeError("elarge_config must be a mapping or YAML string")

    rt = dict(runtime) if isinstance(runtime, Mapping) else {}
    warnings: list[str] = []

    secret_findings = scan_workflow_secrets(
        elarge_config=doc,
        environment=environment,
        runtime=rt,
    )
    if secret_findings:
        summary_msg = "; ".join(f["message"] for f in secret_findings[:3])
        raise ValueError(f"Secret literals detected in workflow: {summary_msg}")

    if "actions" not in doc or not doc["actions"]:
        cfg_root = doc.get("config") if isinstance(doc.get("config"), Mapping) else doc
        if isinstance(cfg_root, Mapping) and "trainer" in cfg_root:
            doc["actions"] = ["validate", "train"]
        else:
            doc["actions"] = ["validate"]
            warnings.append("No actions specified; defaulted to ['validate'].")

    tracking_env = _inject_tracking(doc, tracking=tracking, workflow_meta=workflow_meta)

    config_filename = _validate_filename(
        str(rt.get("config_filename") or DEFAULT_CONFIG_FILENAME),
        label="runtime.config_filename",
    )
    python_executable = _validate_python_executable(str(rt.get("python_executable") or "python"))
    raw_extra_args = rt.get("extra_elarge_args") or ()
    if isinstance(raw_extra_args, str) or not isinstance(raw_extra_args, Sequence):
        raise ValueError("runtime.extra_elarge_args must be a sequence of strings")
    extra_elarge_args: list[str] = []
    for arg in raw_extra_args:
        arg_str = str(arg)
        if "\x00" in arg_str or "\n" in arg_str or "\r" in arg_str:
            raise ValueError("runtime.extra_elarge_args entries must not contain NUL or newline characters")
        if arg_str not in SUPPORTED_EXTRA_ELARGE_ARGS:
            supported = ", ".join(sorted(SUPPORTED_EXTRA_ELARGE_ARGS))
            raise ValueError(
                f"Unsupported runtime.extra_elarge_args entry {arg_str!r}; only {supported} is supported."
            )
        extra_elarge_args.append(arg_str)

    raw_imports = rt.get("python_imports") or ()
    if isinstance(raw_imports, str) or not isinstance(raw_imports, Sequence):
        raise ValueError("runtime.python_imports must be a sequence of dotted module names")
    python_imports = [validate_python_import(str(mod)) for mod in raw_imports]

    raw_hooks = rt.get("python_hooks") or ()
    if not isinstance(raw_hooks, Sequence) or isinstance(raw_hooks, str):
        raise ValueError("runtime.python_hooks must be a sequence of hook mappings")
    normalized_hooks = _normalize_hooks(raw_hooks)
    enabled_hooks = [hook for hook in normalized_hooks if hook["enabled"]]

    raw_packages = rt.get("extra_packages") or ()
    if not isinstance(raw_packages, Sequence) or isinstance(raw_packages, str):
        raise ValueError("runtime.extra_packages must be a sequence of package mappings")
    extra_packages = _normalize_extra_packages(
        raw_packages,
        allowed_git_hosts=allowed_git_hosts,
        resolve_refs=resolve_refs,
        resolve_dns=resolve_dns,
        resolver=resolver,
        fetcher=fetcher,
        secret_mounts=secret_mounts,
        warnings=warnings,
    )

    setup, setup_summary = build_easydel_setup(
        rt,
        hardware=hardware,
        allowed_git_hosts=allowed_git_hosts,
        resolve_refs=resolve_refs,
        resolve_dns=resolve_dns,
        resolver=resolver,
        fetcher=fetcher,
    )
    setup_summary["extra_packages"] = [
        {
            "id": pkg["id"],
            "kind": pkg["kind"],
            "label": pkg["label"],
            **(
                {
                    "repository_url": pkg["repository_url"],
                    "ref": pkg["ref"],
                    "resolved_commit": pkg["resolved_commit"],
                    "subdirectory": pkg["subdirectory"],
                    "extras": pkg["extras"],
                    "no_deps": pkg["no_deps"],
                    "editable": pkg["editable"],
                    "auth_secret_mount": pkg["auth_secret_mount"],
                }
                if pkg["kind"] == "git"
                else {"package_spec": pkg["package_spec"], "no_deps": pkg["no_deps"]}
            ),
        }
        for pkg in extra_packages
    ]
    if (
        setup_summary.get("install_mode") == "easydel_setup"
        and setup_summary.get("resolved_commit") is None
        and not resolve_refs
    ):
        warnings.append(
            f"EasyDeL ref {setup_summary['ref']!r} is not yet pinned to a commit SHA; it will resolve at launch time."
        )

    yaml_text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=False)

    launcher_python: str | None = None
    command_parts: list[str] = ["set -euo pipefail"]

    if extra_packages:
        command_parts.append(_render_extra_packages_shell(extra_packages, python_executable=python_executable))

    command_parts.append(_base64_write_snippet(config_filename, yaml_text))

    if python_imports or enabled_hooks:
        launcher_python = render_launcher_python(
            config_filename=config_filename,
            python_imports=python_imports,
            python_hooks=enabled_hooks,
        )
        command_parts.append(_base64_write_snippet(DEFAULT_LAUNCHER_FILENAME, launcher_python))
        exec_argv = [python_executable, DEFAULT_LAUNCHER_FILENAME, *extra_elarge_args]
    else:
        exec_argv = [python_executable, "-m", ELARGE_MODULE, "--config", config_filename, *extra_elarge_args]

    command_parts.append(shlex.join(exec_argv))
    command = "\n".join(command_parts) + "\n"

    dependencies: list[str] = [str(dep) for dep in (rt.get("extra_dependencies") or ())]
    has_torch = any(requirement_name(dep) == "torch" for dep in dependencies)
    if setup_summary.get("install_mode") == "preinstalled" and bool(rt.get("torch_cpu", True)) and not has_torch:
        dependencies.extend(torch_cpu_requirements())

    return {
        "yaml": yaml_text,
        "launcher_python": launcher_python,
        "command": command,
        "setup": setup,
        "setup_summary": setup_summary,
        "dependencies": dependencies,
        "tracking_env": tracking_env,
        "warnings": warnings,
    }
