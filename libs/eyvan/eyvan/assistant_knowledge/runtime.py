# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared EasyDeL runtime bootstrap, SSRF-safe Git ref resolution, and workflow renderer.

Pure stdlib + lazy PyYAML/``WorkloadSetup`` (zero EasyDeL/JAX imports, zero ``eyvan.sdk``
imports, zero ``os.environ`` knobs). Shared with :mod:`eyvan.sdk.client.easydel_setup`.
"""

from __future__ import annotations

import base64
import json
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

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

if TYPE_CHECKING:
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

DEFAULT_REPO, DEFAULT_BRANCH = "erfanzar/EasyDeL", "main"
ACCELERATORS: tuple[str, ...] = ("tpu", "cuda", "cpu")
INSTALL_MODES: tuple[str, ...] = ("easydel_setup", "preinstalled", "custom_setup")
HOOK_TARGETS: tuple[str, ...] = tuple(
    "pre_init register_optimizer reward_func env_factory data_transform pre_action post_action custom_step".split()
)
HOOK_INVOKE_MODES: tuple[str, ...] = ("call", "factory", "pass_ref")
ELARGE_MODULE = "easydel.scripts.elarge"
DEFAULT_CONFIG_FILENAME, DEFAULT_LAUNCHER_FILENAME = "easydel-workflow.yaml", "run_easydel_workflow.py"
SUPPORTED_EXTRA_ELARGE_ARGS: frozenset[str] = frozenset({"--dry-run"})
TORCH_CPU_VERSION = "2.8.0"

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_PYTHON_EXE_RE = re.compile(r"^[A-Za-z0-9_./+-]{1,128}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9._/-]{1,256}$")
_CUDA_TAGS = tuple("h100 h200 a100 l4 b200 gpu cuda a2- a3- g2-".split())
_TRACK_ENV = (
    ("workflow_id", "EYVAN_WORKFLOW_ID"),
    ("version", "EYVAN_WORKFLOW_VERSION"),
    ("launch_id", "EYVAN_WORKFLOW_LAUNCH_ID"),
)
_GIT_KEYS = tuple(
    "id kind label repository_url ref resolved_commit subdirectory extras no_deps editable auth_secret_mount".split()
)
_PYPI_KEYS = ("id", "kind", "label", "package_spec", "no_deps")
_RESOLVE_TIMEOUT_S, _MAX_AD_BYTES = 20.0, 16 * 1024 * 1024

RefFetcher = Callable[[str], bytes]


def _clone(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _clone(x) for k, x in v.items()}
    return [_clone(x) for x in v] if isinstance(v, list) else v


def _nonempty_str(v: Any) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def _has_train_action(actions: Sequence[Any]) -> bool:
    return any(
        (isinstance(a, str) and a.strip().lower() == "train") or (isinstance(a, Mapping) and "train" in a)
        for a in actions
    )


def _load_yaml(text: str) -> Any:
    import yaml

    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _dump_yaml(data: Any) -> str:
    import yaml

    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
    return yaml.dump(data, Dumper=dumper, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _check_extra_elarge_arg(raw_arg: Any) -> str:
    arg = str(raw_arg)
    if any(c in arg for c in ("\x00", "\n", "\r")):
        raise ValueError("runtime.extra_elarge_args entries must not contain NUL or newline characters.")
    if arg not in SUPPORTED_EXTRA_ELARGE_ARGS:
        sup = ", ".join(sorted(SUPPORTED_EXTRA_ELARGE_ARGS))
        raise ValueError(f"Unsupported runtime.extra_elarge_args entry {arg!r}; only {sup} is supported.")
    return arg


def _require_seq(v: Any, label: str) -> Sequence[Any]:
    if v is None:
        return ()
    if isinstance(v, str) or not isinstance(v, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return v


def _check_choice(val: str, allowed: Sequence[str], label: str) -> str:
    if val not in allowed:
        raise ValueError(f"{label} must be one of {', '.join(allowed)}; got {val!r}")
    return val


def _iter_mappings(raw_items: Sequence[Any] | None, prefix: str, label: str) -> list[tuple[str, str, Mapping[str, Any]]]:
    out, seen = [], set()
    for idx, raw in enumerate(raw_items or ()):
        path = f"{label}[{idx}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{path} must be a mapping")
        item_id = str(raw.get("id") or f"{prefix}_{idx}")
        if not _SAFE_ID_RE.fullmatch(item_id):
            raise ValueError(f"{path}.id {item_id!r} must match [A-Za-z0-9][A-Za-z0-9._-]*")
        if item_id in seen:
            raise ValueError(f"duplicate {label} id {item_id!r}")
        seen.add(item_id)
        out.append((path, item_id, raw))
    return out


def torch_cpu_requirements() -> list[str]:
    """Return marker-selected CPU-only torch requirements, one per (Python, machine)."""

    base = f"https://download.pytorch.org/whl/cpu/torch-{TORCH_CPU_VERSION}%2Bcpu"
    return [
        f"torch @ {base}-cp{py.replace('.', '')}-cp{py.replace('.', '')}-manylinux_2_28_{arch}.whl "
        f'; python_version == "{py}" and platform_machine == "{arch}" and sys_platform == "linux"'
        for py in ("3.11", "3.12", "3.13")
        for arch in ("x86_64", "aarch64")
    ]


def requirement_name(requirement: str) -> str | None:
    """Return the normalized project name of a requirement string, or ``None`` when absent."""

    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return re.sub(r"[-_.]+", "-", m.group(1)).lower() if m else None


def read_easydel_setup_script() -> str:
    """Read the bundled ``easydel_setup.sh`` package resource without importing ``eyvan.sdk``."""

    return resources.files("eyvan").joinpath("sdk", "client", "easydel_setup.sh").read_text(encoding="utf-8")


def repository_url(repo: str) -> str:
    """Return the canonical ``https://`` git URL for ``owner/name`` or an ``https://`` URL."""

    return normalize_git_repository_url(repo)


def parse_advertised_refs(body: bytes) -> dict[str, str]:
    """Map ref names to commits from a git smart-HTTP ``info/refs`` advertisement."""

    refs, offset = {}, 0
    while offset < len(body):
        try:
            length = int(body[offset : offset + 4], 16)
        except ValueError as err:
            raise ValueError("the repository did not answer with a git ref advertisement") from err
        if length == 0:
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


@dataclass(frozen=True, slots=True)
class _GitPolicy:
    allowed_hosts: Sequence[str] | None = DEFAULT_ALLOWED_GIT_HOSTS
    resolve_dns: bool = False
    resolver: DnsResolver | None = None
    fetcher: RefFetcher | None = None
    resolve_refs: bool = False

    def url(self, repo: str) -> str:
        if self.allowed_hosts is None:
            return repository_url(repo)
        return validate_git_repository_url(
            repo, allowed_hosts=self.allowed_hosts, resolve_dns=self.resolve_dns, resolver=self.resolver
        )

    def check_https(self, target: str, source: str) -> None:
        if not target.startswith("https://"):
            raise ValueError(f"{source} redirected away from https")
        if self.allowed_hosts is not None:
            self.url(target.split("?", 1)[0])

    def _fetch(self, repo_url: str) -> bytes:
        return _fetch_advertised_refs(
            repo_url, allowed_hosts=self.allowed_hosts, resolve_dns=self.resolve_dns, resolver=self.resolver
        )

    def commit(self, repo_url: str, ref: str, explicit: Any, label: str) -> str | None:
        if explicit is not None and not (isinstance(explicit, str) and not explicit.strip()):
            if not isinstance(explicit, str) or not _COMMIT_RE.fullmatch(cand := explicit.strip()):
                raise ValueError(f"{label} {explicit!r} must be a 40-character lowercase hex SHA")
            return cand
        if _COMMIT_RE.fullmatch(ref):
            return ref
        return resolve_commit(repo_url, ref, fetcher=self.fetcher or self._fetch) if self.resolve_refs else None


def _fetch_advertised_refs(
    repository: str,
    *,
    allowed_hosts: Sequence[str] | None = None,
    resolve_dns: bool = False,
    resolver: DnsResolver | None = None,
) -> bytes:
    """Download the ref advertisement of an ``https://`` git repository."""

    import urllib.request

    policy = _GitPolicy(allowed_hosts, resolve_dns, resolver)
    if allowed_hosts is not None:
        policy.url(repository)

    class _SafeRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            resolved = urljoin(req.full_url, newurl)
            policy.check_https(resolved, req.full_url)
            return super().redirect_request(req, fp, code, msg, headers, resolved)

    req = urllib.request.Request(
        f"{repository}/info/refs?service=git-upload-pack", headers={"User-Agent": "git/2 eyvan-runtime"}
    )
    try:
        with urllib.request.build_opener(_SafeRedirect()).open(req, timeout=_RESOLVE_TIMEOUT_S) as resp:
            policy.check_https(str(resp.geturl()), repository)
            body: bytes = resp.read(_MAX_AD_BYTES + 1)
    except OSError as err:
        raise ValueError(f"could not list the branches of {repository}: {err}") from err
    if len(body) > _MAX_AD_BYTES:
        raise ValueError(f"the ref list of {repository} is larger than {_MAX_AD_BYTES} bytes")
    return body


def resolve_commit(repository: str, ref: str, *, fetcher: RefFetcher | None = None) -> str:
    """Return the commit a branch or tag names now; a full 40-char commit is returned as is."""

    if _COMMIT_RE.fullmatch(ref):
        return ref
    refs = parse_advertised_refs((fetcher or _fetch_advertised_refs)(repository))
    base = (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}")
    names = ((ref, f"{ref}^{{}}") if ref.startswith("refs/") else ()) + base
    if (sha := next((refs[n] for n in names if n in refs), None)) is not None:
        return sha
    raise ValueError(f"{ref!r} is not a branch or tag of {repository}; pass a 40-char commit to skip lookup")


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

    policy = _GitPolicy(allowed_hosts, resolve_dns, resolver, fetcher, resolve_refs=True)
    url = policy.url(repo)
    sha = policy.commit(url, validate_git_ref(ref), None, "ref")
    assert sha is not None
    return url, sha


@dataclass(frozen=True, slots=True)
class EasyDeLSetup:
    """Install EasyDeL on every host of a job, before it starts."""

    branch: str = DEFAULT_BRANCH
    repo: str = DEFAULT_REPO
    accelerator: str = "tpu"
    torch_cpu: bool = False

    def __post_init__(self) -> None:
        repository_url(self.repo)
        validate_git_ref(self.branch)
        _check_choice(self.accelerator, ACCELERATORS, "accelerator")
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

        from eyvan.records import WorkloadSetup

        policy = _GitPolicy(allowed_hosts, resolve_dns, resolver, fetcher, resolve_refs=True)
        repo_url = policy.url(self.repo)
        resolved = policy.commit(repo_url, self.branch, commit, "resolved commit")
        assert resolved is not None
        args: tuple[str, ...] = ("--repo", repo_url, "--ref", resolved, "--accelerator", self.accelerator)
        return WorkloadSetup(
            script=read_easydel_setup_script(), args=args + (("--torch-cpu",) if self.torch_cpu else ())
        )


def _infer_accelerator(accel: str, hardware: Mapping[str, Any] | None) -> str:
    if accel in ACCELERATORS:
        return accel
    if accel != "auto":
        raise ValueError(f"accelerator must be 'auto' or one of {', '.join(ACCELERATORS)}; got {accel!r}")
    shape = str(hardware.get("shape") or "").strip().lower() if isinstance(hardware, Mapping) else ""
    if any(t in shape for t in _CUDA_TAGS):
        return "cuda"
    return "cpu" if ("cpu" in shape and not shape.startswith(("v4-", "v5", "v6", "tpu"))) else "tpu"


def _build_setup(
    rt: Mapping[str, Any], hardware: Mapping[str, Any] | None, policy: _GitPolicy
) -> tuple[WorkloadSetup | None, dict[str, Any]]:
    mode = _check_choice(str(rt.get("install_mode", "easydel_setup")), INSTALL_MODES, "install_mode")
    if mode == "preinstalled":
        accel = _infer_accelerator(str(rt.get("accelerator", "auto")), hardware)
        return None, {"install_mode": "preinstalled", "accelerator": accel, "torch_cpu": bool(rt.get("torch_cpu", True))}
    if mode == "custom_setup":
        from eyvan.records import WorkloadSetup

        if not _nonempty_str(script := rt.get("custom_setup_script")):
            raise ValueError("custom_setup_script is required when install_mode='custom_setup'")
        assert isinstance(script, str)
        return WorkloadSetup(script=script), {"install_mode": "custom_setup", "script_bytes": len(script.encode())}

    repo, ref = str(rt.get("repo") or DEFAULT_REPO), validate_git_ref(str(rt.get("ref") or DEFAULT_BRANCH))
    accel, tc = _infer_accelerator(str(rt.get("accelerator", "auto")), hardware), bool(rt.get("torch_cpu", True))
    repo_url = policy.url(repo)
    sha = policy.commit(repo_url, ref, rt.get("resolved_commit"), "runtime.resolved_commit")
    setup = EasyDeLSetup(ref, repo_url, accel, tc).to_workload_setup(commit=sha) if sha else None
    s0 = {"install_mode": "easydel_setup", "repo": repo, "repository_url": repo_url, "ref": ref}
    s1 = {"pin_ref": bool(rt.get("pin_ref", True)), "resolved_commit": sha, "accelerator": accel, "torch_cpu": tc}
    return setup, {**s0, **s1}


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
    return _build_setup(rt, hardware, _GitPolicy(allowed_git_hosts, resolve_dns, resolver, fetcher, resolve_refs))


def _b64_write(path: str, content: str) -> str:
    enc = base64.b64encode(content.encode("utf-8")).decode("ascii")
    body = "\n".join(enc[i : i + 76] for i in range(0, len(enc), 76))
    return f"base64 -d <<'EOF' > {shlex.quote(path)}\n{body}\nEOF"


def _normalize_extra_packages(
    raw_packages: Sequence[Mapping[str, Any]],
    policy: _GitPolicy,
    secret_mounts: Mapping[str, str] | None,
    warnings: list[str],
) -> list[dict[str, Any]]:
    out = []
    for p, pid, raw in _iter_mappings(raw_packages, "pkg", "extra_packages"):
        kind = _check_choice(str(raw.get("kind") or "git"), ("git", "pypi"), f"{p}.kind")
        item: dict[str, Any] = {
            "id": pid,
            "kind": kind,
            "label": str(raw.get("label") or pid),
            "no_deps": bool(raw.get("no_deps", False)),
        }
        if kind == "pypi":
            if not (clean := _nonempty_str(raw.get("package_spec"))):
                raise ValueError(f"{p}.package_spec is required for kind='pypi'")
            if any(c in clean for c in ("\x00", "\n", "\r")) or clean.startswith("-"):
                raise ValueError(f"{p}.package_spec {clean!r} is invalid")
            item.update({"package_spec": clean, "editable": False})
        else:
            if not (repo := _nonempty_str(raw.get("repo"))):
                raise ValueError(f"{p}.repo is required for kind='git'")
            repo_url, ref = policy.url(repo), validate_git_ref(str(raw.get("ref") or DEFAULT_BRANCH))
            sha = policy.commit(repo_url, ref, raw.get("resolved_commit"), f"{p}.resolved_commit")
            subdir = None
            if raw.get("subdirectory") is not None and (cand := str(raw["subdirectory"]).strip().strip("/")):
                if not _SAFE_SUBDIR_RE.fullmatch(cand) or cand.startswith("/") or ".." in cand.split("/"):
                    raise ValueError(f"{p}.subdirectory {raw['subdirectory']!r} is not a safe relative path")
                subdir = cand
            extras = [str(ex).strip() for ex in _require_seq(raw.get("extras"), f"{p}.extras")]
            if bad := next((ex for ex in extras if not _SAFE_ID_RE.fullmatch(ex)), None):
                raise ValueError(f"{p}.extras entry {bad!r} is invalid")
            auth = None
            if raw.get("auth_secret_mount") is not None and (raw_a := str(raw["auth_secret_mount"]).strip()):
                auth = validate_env_var_name(raw_a)
                if secret_mounts is not None and auth not in secret_mounts:
                    warnings.append(f"{p} ({pid}) references auth_secret_mount={auth!r}, not in secret_mounts.")
            item.update(
                {"repo": repo, "repository_url": repo_url, "ref": ref, "resolved_commit": sha, "subdirectory": subdir}
            )
            item.update({"extras": extras, "editable": bool(raw.get("editable", False)), "auth_secret_mount": auth})
        out.append(item)
    return out


_EXTRA_PACKAGES_PREAMBLE = r"""
_eyvan_find_cache_root() {
  if [ -n "${EYVAN_RUNTIME_ENV_DIR:-}" ]; then
    _p="$(dirname "$EYVAN_RUNTIME_ENV_DIR")"
    [ "$(basename "$EYVAN_RUNTIME_ENV_DIR")" = "runtime-envs" ] && [ -w "$_p" ] && { printf '%s\n' "$_p"; return 0; }
  fi
  [ -d "/var/lib/eyvan" ] && [ -w "/var/lib/eyvan" ] && { printf '%s\n' "/var/lib/eyvan"; return 0; }
  [ -n "${HOME:-}" ] && mkdir -p "${HOME}/.eyvan" 2>/dev/null && { printf '%s\n' "${HOME}/.eyvan"; return 0; }
  return 1
}
_eyvan_pip_install() {
  _py="$1"; shift
  if command -v uv >/dev/null 2>&1; then env -u EYVAN_JAX_MULTIHOST uv pip install --python "$_py" "$@"
  else env -u EYVAN_JAX_MULTIHOST "$_py" -m pip install "$@"; fi
}
_eyvan_install_git_pkg() {
  _py="$1"; _id="$2"; _url="$3"; _ref="$4"; _sub="$5"; _ext="$6"; _nd="$7"; _ed="$8"; _auth="$9"
  _w="$(mktemp -d "${TMPDIR:-/tmp}/eyvan-pkg.XXXXXX")"; _ap=""
  _cleanup() { [ -n "$_ap" ] && rm -f "$_ap"; rm -rf "$_w"; }; trap _cleanup RETURN
  _ge=(GIT_TERMINAL_PROMPT=0)
  if [ -n "$_auth" ]; then
    _ap="$_w/git-askpass.sh"
    cat <<'ASKPASS_EOF' > "$_ap"
#!/usr/bin/env sh
case "$1" in *Username*) printf '%s\n' "x-access-token" ;; *) printenv "$EYVAN_PKG_AUTH_ENV" 2>/dev/null || true ;; esac
ASKPASS_EOF
    chmod 700 "$_ap"; _ge+=(GIT_ASKPASS="$_ap" EYVAN_PKG_AUTH_ENV="$_auth")
  fi
  [ "$_ed" = "1" ] && { _dir=".eyvan-packages/${_id}"; rm -rf "$_dir"; mkdir -p ".eyvan-packages"; } || _dir="$_w/src"
  _mir=0
  if [ -z "$_auth" ] && _cr="$(_eyvan_find_cache_root)" && mkdir -p "$_cr/git-mirrors" 2>/dev/null; then
    _hpy='import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode("utf-8")).hexdigest()[:24])'
    _m="$_cr/git-mirrors/$(env -u EYVAN_JAX_MULTIHOST "$_py" -I -c "$_hpy" "$_url").git"
    [ -f "$_m/HEAD" ] || { rm -rf "$_m"; git init -q --bare "$_m"; git -C "$_m" remote add origin "$_url"; }
    _rs="+refs/heads/*:refs/heads/*"; _ts="+refs/tags/*:refs/tags/*"
    if env "${_ge[@]}" git -C "$_m" fetch -q --no-tags origin "$_ref" 2>/dev/null \
       || env "${_ge[@]}" git -C "$_m" fetch -q --no-tags origin "$_rs" "$_ts" 2>/dev/null; then
      _rev="$(git -C "$_m" rev-parse --verify "${_ref}^{commit}" 2>/dev/null \
        || git -C "$_m" rev-parse --verify "refs/heads/${_ref}^{commit}" 2>/dev/null \
        || git -C "$_m" rev-parse --verify "refs/tags/${_ref}^{commit}" 2>/dev/null || true)"
      if [ -n "$_rev" ]; then
        git init -q "$_dir"; printf '%s/objects\n' "$_m" > "$_dir/.git/objects/info/alternates"
        git -C "$_dir" -c advice.detachedHead=false checkout -q --detach "$_rev"; _mir=1
      fi
    fi
  fi
  if [ "$_mir" = "0" ]; then
    git init -q "$_dir"; git -C "$_dir" remote add origin "$_url"
    env "${_ge[@]}" git -C "$_dir" fetch -q --depth 1 origin "$_ref" 2>/dev/null \
      || env "${_ge[@]}" git -C "$_dir" fetch -q origin
    git -C "$_dir" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD 2>/dev/null \
      || git -C "$_dir" -c advice.detachedHead=false checkout -q --detach "$_ref"
  fi
  _t="${_dir}${_sub:+/${_sub}}${_ext:+[${_ext}]}"
  _pa=(); [ "$_nd" = "1" ] && _pa+=(--no-deps); [ "$_ed" = "1" ] && _pa+=(-e "$_t") || _pa+=("$_t")
  _eyvan_pip_install "$_py" "${_pa[@]}"
}
""".strip()


def _render_extra_packages_shell(packages: Sequence[Mapping[str, Any]], *, python_executable: str) -> str:
    lines = [_EXTRA_PACKAGES_PREAMBLE]
    for p in packages:
        if p["kind"] == "pypi":
            args = (["--no-deps"] if p["no_deps"] else []) + [p["package_spec"]]
            lines.append(shlex.join(["_eyvan_pip_install", python_executable, *args]))
        else:
            g = p.get
            a = [p["id"], p["repository_url"], g("resolved_commit") or p["ref"], g("subdirectory") or ""]
            b = [",".join(g("extras") or ()), "1" if g("no_deps") else "0", "1" if g("editable") else "0"]
            lines.append(shlex.join(["_eyvan_install_git_pkg", python_executable, *a, *b, g("auth_secret_mount") or ""]))
    return "\n".join(lines)


def _normalize_hooks(raw_hooks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for p, hid, raw in _iter_mappings(raw_hooks, "hook", "python_hooks"):
        target = _check_choice(str(raw.get("target") or ""), HOOK_TARGETS, f"{p}.target")
        ep = str(raw.get("entrypoint") or "")
        validate_hook_entrypoint(ep)
        mode = _check_choice(str(raw.get("invoke_mode") or "call"), HOOK_INVOKE_MODES, f"{p}.invoke_mode")
        if (raw_in := raw.get("inputs")) is None:
            inputs: dict[str, Any] = {}
        elif isinstance(raw_in, Mapping):
            try:
                inputs = json.loads(json.dumps(dict(raw_in)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{p}.inputs must be JSON-serializable: {exc}") from exc
        else:
            raise ValueError(f"{p}.inputs must be a mapping")
        if findings := scan_python_hooks_secrets([raw]):
            raise ValueError(findings[0]["message"])
        h = {"id": hid, "label": str(raw.get("label") or hid), "target": target, "entrypoint": ep}
        out.append({**h, "invoke_mode": mode, "inputs": inputs, "enabled": bool(raw.get("enabled", True))})
    return out


_LAUNCHER_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated Eyvan EasyDeL workflow launcher (zero eval/exec)."""
from __future__ import annotations
import argparse
import functools
import importlib
import json
from typing import Any
import yaml
CONFIG_PATH: str = {config_json}
PYTHON_IMPORTS: list[str] = json.loads({imports_json})
PYTHON_HOOKS: list[dict[str, Any]] = json.loads({hooks_json})
def _invoke(hook: dict[str, Any], *pos: Any, as_value: bool = False) -> Any:
    mod, attr = hook["entrypoint"].split(":", 1)
    fn: Any = importlib.import_module(mod)
    for part in attr.split("."):
        fn = getattr(fn, part)
    inputs, mode = dict(hook.get("inputs") or {{}}), hook.get("invoke_mode", "call")
    if mode not in ("call", "factory", "pass_ref"):
        raise ValueError(f"Unsupported hook invoke_mode: {{mode!r}}")
    if as_value and mode == "pass_ref":
        return functools.partial(fn, **inputs) if inputs else fn
    return fn(*pos, **inputs)
def _compose(transforms: list[Any], existing: Any | None = None) -> Any:
    chain = ([existing] if callable(existing) else []) + list(transforms)
    if len(chain) == 1:
        return chain[0]
    def _run(ex: Any) -> Any:
        for fn in chain:
            ex = fn(ex)
        return ex
    return _run
def main(argv: list[str] | None = None) -> list[tuple[str, Any]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for mod in PYTHON_IMPORTS:
        importlib.import_module(mod)
    if args.dry_run:
        hooks = [{{k: h[k] for k in ("id", "target", "entrypoint", "invoke_mode")}} for h in PYTHON_HOOKS]
        print(json.dumps({{"config_path": CONFIG_PATH, "python_imports": PYTHON_IMPORTS, "hooks": hooks}}, indent=2))
        return []
    by_target: dict[str, list[dict[str, Any]]] = {{}}
    for hook in PYTHON_HOOKS:
        by_target.setdefault(str(hook.get("target") or ""), []).append(hook)
    def _vals(target: str) -> list[Any]:
        return [_invoke(h, as_value=True) for h in by_target.get(target, ())]
    _vals("pre_init")
    opts = [v.strip() for v in _vals("register_optimizer") if isinstance(v, str) and v.strip()]
    rewards, envs, xforms = _vals("reward_func"), _vals("env_factory"), _vals("data_transform")
    from easydel.infra import eLargeModel
    from easydel.scripts.elarge import _extract_config_and_actions, _parse_action, _run_action
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        _, actions = _extract_config_and_actions(yaml.safe_load(fh) or {{}})
    elm = eLargeModel.from_yaml(CONFIG_PATH)
    if opts:
        elm.config.setdefault("trainer", {{}})["optimizer"] = opts[-1]
    train_kw: dict[str, Any] = {{}}
    if rewards:
        train_kw["reward_funcs"] = rewards[0] if len(rewards) == 1 else rewards
    if envs:
        train_kw["env_factory"] = envs[-1]
    if xforms:
        informs = (elm.config.get("mixture") or {{}}).get("informs")
        if isinstance(informs, list) and informs:
            for inf in informs:
                if isinstance(inf, dict):
                    inf["format_callback"] = _compose(xforms, inf.get("format_callback"))
        else:
            train_kw["formatting_func"] = _compose(xforms)
    for hook in by_target.get("pre_action", ()):
        _invoke(hook, elm)
    custom = by_target.get("custom_step", [])
    by_id, executed, results = {{h["id"]: h for h in custom}}, set(), []
    def _run_custom(hook: dict[str, Any]) -> None:
        if hook["id"] not in executed:
            executed.add(hook["id"])
            results.append((f"custom_step:{{hook['id']}}", _invoke(hook, elm, results)))
    for item in actions:
        name, val = _parse_action(item)
        norm = name.strip().lower().replace("-", "_")
        if norm == "train":
            results.append(("train", elm.train(**train_kw)))
        elif norm == "custom_step":
            raw_id = val if isinstance(val, str) else (val.get("id") if isinstance(val, dict) else None)
            if isinstance(raw_id, str) and (sid := raw_id.strip()):
                if sid not in by_id:
                    raise SystemExit(f"Unknown custom_step hook id: {{sid!r}}")
                _run_custom(by_id[sid])
            else:
                for hook in custom:
                    _run_custom(hook)
        else:
            results.append((norm, _run_action(elm, name, val)))
    for hook in custom:
        _run_custom(hook)
    for hook in by_target.get("post_action", ()):
        _invoke(hook, elm, results)
    return results
if __name__ == "__main__":
    main()
'''


def _render_launcher_text(config_filename: str, imports: Sequence[str], hooks: Sequence[Mapping[str, Any]]) -> str:
    payload = [{k: h[k] for k in ("id", "label", "target", "entrypoint", "invoke_mode", "inputs")} for h in hooks]
    return _LAUNCHER_TEMPLATE.format(
        config_json=json.dumps(config_filename),
        imports_json=json.dumps(json.dumps(list(imports), indent=2, ensure_ascii=False)),
        hooks_json=json.dumps(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)),
    )


def render_launcher_python(
    *, config_filename: str, python_imports: Sequence[str], python_hooks: Sequence[Mapping[str, Any]]
) -> str:
    """Generate a clean, readable, ``eval``/``exec``-free Python launcher for EasyDeL workflows."""

    imports = [validate_python_import(m) for m in python_imports]
    return _render_launcher_text(config_filename, imports, [h for h in _normalize_hooks(python_hooks) if h["enabled"]])


def _inject_tracking(
    doc: dict[str, Any], *, tracking: Mapping[str, Any] | None, workflow_meta: Mapping[str, Any] | None
) -> dict[str, str]:
    meta = workflow_meta if isinstance(workflow_meta, Mapping) else {}
    env = {ek: str(meta[mk]) for mk, ek in _TRACK_ENV if meta.get(mk) is not None and (mk == "version" or meta.get(mk))}
    root = next((doc[k] for k in ("config", "elarge_model", "elm") if isinstance(doc.get(k), dict)), doc)
    trainer, eval_sec, raw_actions = root.get("trainer"), root.get("eval"), doc.get("actions")
    acts = raw_actions if isinstance(raw_actions, list) else ()
    eval_acts = [i["eval"] for i in acts if isinstance(i, dict) and isinstance(i.get("eval"), dict)]
    owner = str(meta["owner"]) if meta.get("owner") else None

    def _pin(target: Any) -> None:
        if owner and isinstance(target, dict) and ("eyvan_track_owner" in target or bool(target.get("use_eyvan_track"))):
            target["eyvan_track_owner"] = owner

    if not isinstance(tracking, Mapping) or not tracking.get("auto_link_eyvan_track", True):
        for t in (trainer, eval_sec, *eval_acts):
            _pin(t)
        return env
    if not isinstance(raw_actions, list):
        return env
    defaults = (
        ("eyvan_track_name", meta.get("launch_name") or meta.get("name")),
        ("eyvan_track_group", tracking.get("run_group") or meta.get("workflow_id")),
        ("eyvan_track_experiment", tracking.get("experiment_id")),
        ("eyvan_track_visibility", tracking.get("run_visibility") or meta.get("visibility")),
    )
    tags = [str(t) for t in (tracking.get("run_tags") or ())]
    if meta.get("workflow_id"):
        tags.append(f"workflow:{meta['workflow_id']}")
    if meta.get("version") is not None:
        tags.append(f"workflow_v:{meta['version']}")

    def _apply(target: dict[str, Any], progress: bool) -> None:
        target.setdefault("use_eyvan_track", True)
        if progress:
            target.setdefault("eyvan_report_progress", bool(tracking.get("report_progress", True)))
        for k, val in defaults:
            if val:
                target.setdefault(k, str(val))
        if owner:
            target["eyvan_track_owner"] = owner
        if merged := list(dict.fromkeys([*(target.get("eyvan_track_tags") or ()), *tags])):
            target["eyvan_track_tags"] = merged

    if isinstance(trainer, dict) and _has_train_action(raw_actions):
        _apply(trainer, True)
    for act in eval_acts:
        _apply(act, False)
    _pin(eval_sec)
    return env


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
    """Deterministically compile an EasyDeL ``eLarge`` workflow into runnable artifacts."""

    if isinstance(elarge_config, str):
        if not isinstance(parsed := _load_yaml(elarge_config), dict):
            raise ValueError("elarge_config YAML must parse to a mapping")
        doc = _clone(parsed)
    elif isinstance(elarge_config, Mapping):
        doc = _clone(dict(elarge_config))
    else:
        raise TypeError("elarge_config must be a mapping or YAML string")

    rt, warnings = dict(runtime) if isinstance(runtime, Mapping) else {}, []
    if findings := scan_workflow_secrets(elarge_config=doc, environment=environment, runtime=rt):
        raise ValueError(f"Secret literals detected in workflow: {'; '.join(f['message'] for f in findings[:3])}")
    if not doc.get("actions"):
        cfg_root = doc.get("config") if isinstance(doc.get("config"), Mapping) else doc
        has_tr = isinstance(cfg_root, Mapping) and "trainer" in cfg_root
        doc["actions"] = ["validate", "train"] if has_tr else ["validate"]
        if not has_tr:
            warnings.append("No actions specified; defaulted to ['validate'].")

    tracking_env = _inject_tracking(doc, tracking=tracking, workflow_meta=workflow_meta)
    cfg_file = str(rt.get("config_filename") or DEFAULT_CONFIG_FILENAME)
    if not _SAFE_FILENAME_RE.fullmatch(cfg_file) or ".." in cfg_file:
        raise ValueError(f"runtime.config_filename {cfg_file!r} must be a simple filename")
    py_exe = str(rt.get("python_executable") or "python")
    if not _SAFE_PYTHON_EXE_RE.fullmatch(py_exe) or py_exe.startswith("-"):
        raise ValueError(f"python_executable {py_exe!r} contains disallowed characters")

    def _seq(k: str) -> Sequence[Any]:
        return _require_seq(rt.get(k), f"runtime.{k}")

    policy = _GitPolicy(allowed_git_hosts, resolve_dns, resolver, fetcher, resolve_refs)
    extra_args = [_check_extra_elarge_arg(a) for a in _seq("extra_elarge_args")]
    py_imports = [validate_python_import(str(m)) for m in _seq("python_imports")]
    hooks = [h for h in _normalize_hooks(_seq("python_hooks")) if h["enabled"]]
    extra_pkgs = _normalize_extra_packages(_seq("extra_packages"), policy, secret_mounts, warnings)
    setup, summary = _build_setup(rt, hardware, policy)
    summary["extra_packages"] = [
        {k: p[k] for k in (_GIT_KEYS if p["kind"] == "git" else _PYPI_KEYS)} for p in extra_pkgs
    ]
    if summary.get("install_mode") == "easydel_setup" and summary.get("resolved_commit") is None and not resolve_refs:
        warnings.append(f"EasyDeL ref {summary['ref']!r} is not yet pinned to a commit SHA; resolves at launch.")

    yaml_text, launcher_py, parts = _dump_yaml(doc), None, ["set -euo pipefail"]
    if extra_pkgs:
        parts.append(_render_extra_packages_shell(extra_pkgs, python_executable=py_exe))
    parts.append(_b64_write(cfg_file, yaml_text))
    if py_imports or hooks:
        launcher_py = _render_launcher_text(cfg_file, py_imports, hooks)
        parts.append(_b64_write(DEFAULT_LAUNCHER_FILENAME, launcher_py))
        exec_argv = [py_exe, DEFAULT_LAUNCHER_FILENAME, *extra_args]
    else:
        exec_argv = [py_exe, "-m", ELARGE_MODULE, "--config", cfg_file, *extra_args]
    parts.append(shlex.join(exec_argv))

    deps = [str(d) for d in (rt.get("extra_dependencies") or ())]
    if summary.get("install_mode") == "preinstalled" and rt.get("torch_cpu", True):
        if not any(requirement_name(d) == "torch" for d in deps):
            deps.extend(torch_cpu_requirements())
    r0 = {"yaml": yaml_text, "launcher_python": launcher_py, "command": "\n".join(parts) + "\n", "setup": setup}
    return {**r0, "setup_summary": summary, "dependencies": deps, "tracking_env": tracking_env, "warnings": warnings}
