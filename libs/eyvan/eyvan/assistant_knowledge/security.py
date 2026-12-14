# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Security validators, secret-literal scanning, and SSRF guards for EasyDeL workflows.

Pure stdlib (zero EasyDeL/JAX imports, zero ``os.environ`` knobs).
"""

from __future__ import annotations

import ipaddress
import keyword
import re
import socket
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "BLOCKED_YAML_SECRET_PATHS",
    "DEFAULT_ALLOWED_GIT_HOSTS",
    "ENV_PLACEHOLDER_RE",
    "HOOK_ENTRYPOINT_RE",
    "PYTHON_MODULE_RE",
    "SECRET_TOKEN_PREFIXES",
    "SENSITIVE_ENV_NAMES",
    "SecretFinding",
    "is_env_placeholder",
    "is_public_ip",
    "normalize_git_repository_url",
    "scan_custom_setup_script_secrets",
    "scan_elarge_config_secrets",
    "scan_environment_secrets",
    "scan_extra_dependencies_secrets",
    "scan_extra_packages_secrets",
    "scan_python_hooks_secrets",
    "scan_workflow_secrets",
    "validate_env_var_name",
    "validate_git_ref",
    "validate_git_repository_url",
    "validate_hook_entrypoint",
    "validate_python_import",
]

DEFAULT_ALLOWED_GIT_HOSTS: tuple[str, ...] = ("github.com",)

_DOTTED = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*"
PYTHON_MODULE_RE = re.compile(rf"^{_DOTTED}$")
HOOK_ENTRYPOINT_RE = re.compile(rf"^(?P<module>{_DOTTED}):(?P<attr>{_DOTTED})$")
ENV_PLACEHOLDER_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]*$")
_MAX_IDENT, _MAX_URL = 256, 1024

SENSITIVE_ENV_NAMES: frozenset[str] = frozenset(
    "ANTHROPIC_API_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN "
    "EYVAN_API_KEY EYVAN_TOKEN EYVAN_TRACK_TOKEN GEMINI_API_KEY GH_TOKEN GITHUB_TOKEN "
    "GITLAB_TOKEN GOOGLE_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN OPENAI_API_KEY "
    "PRIME_API_KEY WANDB_API_KEY".split()
)
_SENSITIVE_ENV_SUFFIXES = tuple("_TOKEN _API_KEY _SECRET _SECRET_KEY _PASSWORD _PRIVATE_KEY _ACCESS_KEY".split())
SECRET_TOKEN_PREFIXES: tuple[str, ...] = (
    *"hf_ ghp_ gho_ ghu_ ghs_ ghr_ github_pat_ sk- AIza wandb_ eyv_ glpat- AKIA xoxb- xoxp-".split(),
    "-----BEGIN ",
)
BLOCKED_YAML_SECRET_PATHS: frozenset[str] = frozenset(
    "esurge.distributed.distributed_auth_token mixture.save.hub_token "
    "serve.admin_key serve.replicas.auth_token serve_replica.auth_token".split()
)
_SENSITIVE_YAML_KEYS = frozenset(
    "access_token admin_key api_key auth_token bearer_token hub_token "
    "password private_key refresh_token secret secret_key token".split()
)
_SENSITIVE_YAML_SUFFIXES = tuple("_token _api_key _secret _secret_key _password _private_key".split())
_NON_SECRET_TOKENS = frozenset(
    "audio_token bos_token cls_token eos_token image_token mask_token pad_token "
    "reasoning_end_token reasoning_start_token sep_token stop_token think_end_token "
    "think_start_token tool_call_end_token tool_call_start_token unk_token video_token".split()
)

_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_URL_RE = re.compile(r"(?:git\+)?[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>`()\[\]{};]+")
_INLINE_TOKEN_RE = re.compile(
    r"(?<!\$\{)(?<![A-Za-z0-9_$-])("
    + "|".join(re.escape(p) for p in SECRET_TOKEN_PREFIXES if p != "-----BEGIN ")
    + r")[A-Za-z0-9_./+=-]{3,}"
)
_TEMPLATES: dict[str, tuple[str, str]] = {
    "secret_env_name": ("Env var {s!r} looks like a secret.", "Move {s!r} to secret_mounts."),
    "secret_yaml_path": ("YAML field {p!r} must not hold a plaintext secret.", "Use a ${{ENV_VAR}} placeholder."),
    "secret_yaml_key": ("{s} {p!r} looks like a credential.", "Replace {p!r} with a ${{ENV_VAR}} placeholder."),
    "secret_repo_credentials": ("{s} {p!r} must not embed URL credentials.", "Authenticate {p!r} via secret_mounts."),
    "secret_token_prefix": ("{s} {p!r} contains secret prefix {d!r}.", "Inject the secret via secret_mounts."),
}

SecretFinding = dict[str, str]
DnsResolver = Callable[[str], Sequence[str]]


def _record(out: list[SecretFinding], code: str, path: str, subject: str = "", detail: str = "") -> None:
    mt, rt = _TEMPLATES[code]
    ctx = {"p": path, "s": subject, "d": detail}
    out.append({"code": code, "path": path, "message": mt.format(**ctx), "remediation": rt.format(**ctx)})


def _seq(v: Any) -> Sequence[Any]:
    return v if isinstance(v, Sequence) and not isinstance(v, str) else ()


def is_env_placeholder(value: Any) -> bool:
    """Return ``True`` when ``value`` is a ``${ENV_VAR}`` placeholder reference."""

    return isinstance(value, str) and bool(ENV_PLACEHOLDER_RE.fullmatch(value.strip()))


def _token_prefix(value: str) -> str | None:
    s = value.strip()
    s = s[7:].strip() if s.lower().startswith("bearer ") else s
    return next((p for p in SECRET_TOKEN_PREFIXES if s.startswith(p)), None)


def _has_url_creds(text: str) -> bool:
    if "://" not in text:
        return False
    for m in _URL_RE.finditer(text):
        try:
            u = urlsplit(m.group(0).removeprefix("git+"))
        except ValueError:
            continue
        if u.username is not None or u.password is not None:
            return True
    return False


def _scan_text(
    out: list[SecretFinding],
    text: str,
    path: str,
    subject: str,
    *,
    creds: bool = True,
    prefix: bool = True,
    inline: bool = True,
    stop: bool = True,
) -> None:
    if creds and _has_url_creds(text):
        _record(out, "secret_repo_credentials", path, subject)
        if stop:
            return
    inline_hit = (
        "-----BEGIN " if "-----BEGIN " in text else (m.group(1) if (m := _INLINE_TOKEN_RE.search(text)) else None)
    )
    if (tok := (_token_prefix(text) if prefix else None) or (inline_hit if inline else None)) is not None:
        _record(out, "secret_token_prefix", path, subject, tok)


def _walk_secrets(
    root: Any,
    root_parts: list[str],
    out: list[SecretFinding],
    subject: str,
    *,
    root_key: str | None = None,
    blocklist: bool = False,
    creds: bool = False,
    inline: bool = False,
) -> None:
    def _walk(node: Any, parts: list[str], key_name: str | None) -> None:
        if isinstance(node, str):
            if not (s := node.strip()) or is_env_placeholder(s):
                return
            path = "".join(p if (i == 0 or p.startswith("[")) else f".{p}" for i, p in enumerate(parts))
            if blocklist and key_name is not None:
                c = [p for p in parts if not p.startswith("[")]
                c = c[1:] if c and c[0] in {"config", "elarge_model", "elm"} else c
                c = c[1:] if c and c[0] == "actions" else c
                if ".".join(c) in BLOCKED_YAML_SECRET_PATHS:
                    return _record(out, "secret_yaml_path", path)
            if key_name is not None:
                low = key_name.strip().lower()
                if low not in _NON_SECRET_TOKENS and (
                    low in _SENSITIVE_YAML_KEYS or low.endswith(_SENSITIVE_YAML_SUFFIXES)
                ):
                    return _record(out, "secret_yaml_key", path, subject)
            _scan_text(out, s, path, subject, creds=creds, inline=inline)
        elif isinstance(node, Mapping):
            for rk in sorted(node, key=str):
                _walk(node[rk], [*parts, str(rk)], str(rk))
        elif isinstance(node, list | tuple):
            for i, item in enumerate(node):
                _walk(item, [*parts, f"[{i}]"], None)

    _walk(root, root_parts, root_key)


def scan_environment_secrets(environment: Mapping[str, Any] | None) -> list[SecretFinding]:
    """Scan plaintext ``environment`` mappings for sensitive names or credential token prefixes."""

    out: list[SecretFinding] = []
    for rk in sorted(environment or (), key=str):
        k, val = str(rk), (environment or {})[rk]
        if val is None or not str(val).strip():
            continue
        up, path = k.strip().upper(), f"environment.{k}"
        if up in SENSITIVE_ENV_NAMES or up.endswith(_SENSITIVE_ENV_SUFFIXES):
            _record(out, "secret_env_name", path, k)
        elif (tok := _token_prefix(str(val))) is not None:
            _record(out, "secret_token_prefix", path, "Environment variable", tok)
    return out


def scan_elarge_config_secrets(elarge_config: Mapping[str, Any] | None) -> list[SecretFinding]:
    """Recursively scan an ``eLarge`` config mapping for plaintext secret literals."""

    out: list[SecretFinding] = []
    if elarge_config:
        _walk_secrets(elarge_config, [], out, "YAML key", blocklist=True)
    return out


def scan_extra_packages_secrets(
    extra_packages: Sequence[Any] | None, *, runtime_repo: str | None = None
) -> list[SecretFinding]:
    """Scan ``runtime.repo`` and ``extra_packages`` URLs/specs for embedded credentials or token prefixes."""

    out: list[SecretFinding] = []
    if isinstance(runtime_repo, str) and runtime_repo.strip():
        _scan_text(out, runtime_repo, "runtime.repo", "Git repository URL", prefix=False, inline=False)
    for idx, pkg in enumerate(extra_packages or ()):
        if not isinstance(pkg, Mapping):
            continue
        for key, label, stop in (("repo", "Package repo", True), ("package_spec", "Package spec", False)):
            if isinstance(val := pkg.get(key), str) and val.strip():
                _scan_text(out, val, f"runtime.extra_packages[{idx}].{key}", label, inline=False, stop=stop)
    return out


def scan_python_hooks_secrets(python_hooks: Sequence[Any] | None) -> list[SecretFinding]:
    """Scan ``runtime.python_hooks[*].inputs`` and ``input_schema[*].default`` for plaintext secrets."""

    out: list[SecretFinding] = []
    for idx, hook in enumerate(_seq(python_hooks)):
        if not isinstance(hook, Mapping):
            continue
        hp = ["runtime", "python_hooks", f"[{idx}]"]
        if isinstance(inputs := hook.get("inputs"), Mapping):
            _walk_secrets(inputs, [*hp, "inputs"], out, "Hook input", creds=True, inline=True)
        for fi, field in enumerate(_seq(hook.get("input_schema"))):
            if isinstance(field, Mapping) and field.get("default") is not None:
                rn = field.get("name")
                fn = rn if isinstance(rn, str) and rn.strip() else None
                path = [*hp, "input_schema", f"[{fi}]", "default"]
                _walk_secrets(field["default"], path, out, "Hook schema default", root_key=fn, creds=True, inline=True)
    return out


def scan_custom_setup_script_secrets(custom_setup_script: str | None) -> list[SecretFinding]:
    """Scan ``runtime.custom_setup_script`` for known secret token prefixes and embedded URL credentials."""

    out: list[SecretFinding] = []
    if isinstance(custom_setup_script, str) and custom_setup_script.strip():
        _scan_text(
            out, custom_setup_script, "runtime.custom_setup_script", "Custom setup script", prefix=False, stop=False
        )
    return out


def scan_extra_dependencies_secrets(extra_dependencies: Sequence[Any] | None) -> list[SecretFinding]:
    """Scan ``runtime.extra_dependencies`` entries for embedded URL credentials and secret token prefixes."""

    out: list[SecretFinding] = []
    for idx, dep in enumerate(_seq(extra_dependencies)):
        if isinstance(dep, str) and dep.strip():
            _scan_text(out, dep.strip(), f"runtime.extra_dependencies[{idx}]", "Dependency")
    return out


def scan_workflow_secrets(
    *,
    elarge_config: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> list[SecretFinding]:
    """Run all workflow secret scanners and return combined deterministic findings."""

    out = [*scan_environment_secrets(environment), *scan_elarge_config_secrets(elarge_config)]
    if isinstance(runtime, Mapping):
        repo, script = runtime.get("repo"), runtime.get("custom_setup_script")
        out += [
            *scan_extra_packages_secrets(
                _seq(runtime.get("extra_packages")), runtime_repo=repo if isinstance(repo, str) else None
            ),
            *scan_python_hooks_secrets(_seq(runtime.get("python_hooks"))),
            *scan_custom_setup_script_secrets(script if isinstance(script, str) else None),
            *scan_extra_dependencies_secrets(_seq(runtime.get("extra_dependencies"))),
        ]
    return out


# --------------------------------------------------------------------------- identifiers & SSRF


def _validate_ident(value: str, label: str, *, forbid_dunder: bool = False) -> str:
    if not isinstance(value, str) or not (0 < len(value) <= _MAX_IDENT):
        raise ValueError(f"{label} must be a non-empty string of at most {_MAX_IDENT} characters")
    if not PYTHON_MODULE_RE.fullmatch(value):
        raise ValueError(f"{label} {value!r} is not a valid dotted Python identifier")
    for seg in value.split("."):
        if keyword.iskeyword(seg):
            raise ValueError(f"{label} {value!r} contains Python keyword {seg!r}")
        if forbid_dunder and seg.startswith("__") and seg.endswith("__"):
            raise ValueError(f"{label} {value!r} must not reference dunder attribute {seg!r}")
    return value


def validate_python_import(module_path: str) -> str:
    """Validate a dotted Python module import path (e.g. ``my_opt.register``)."""

    return _validate_ident(module_path, "python_import")


def validate_hook_entrypoint(entrypoint: str) -> tuple[str, str]:
    """Validate a strict ``<dotted_module>:<attr_path>`` hook entrypoint."""

    if not isinstance(entrypoint, str) or not (0 < len(entrypoint) <= _MAX_IDENT):
        raise ValueError(f"hook entrypoint must be a non-empty string of at most {_MAX_IDENT} characters")
    if (m := HOOK_ENTRYPOINT_RE.fullmatch(entrypoint)) is None:
        raise ValueError(f"hook entrypoint {entrypoint!r} must match '<dotted_module>:<attr_path>'")
    return _validate_ident(m.group("module"), "hook entrypoint module"), _validate_ident(
        m.group("attr"), "hook entrypoint attribute", forbid_dunder=True
    )


def validate_env_var_name(name: str) -> str:
    """Validate a shell environment variable identifier (used for ``auth_secret_mount``)."""

    if not isinstance(name, str) or not _ENV_VAR_NAME_RE.fullmatch(name):
        raise ValueError(f"environment variable name {name!r} must be a valid shell identifier")
    return name


def validate_git_ref(ref: str) -> str:
    """Validate a git branch, tag, or 40-char commit SHA (rejects option injection and traversal)."""

    bad = not isinstance(ref, str) or not (0 < len(ref) <= 128) or not _GIT_REF_RE.fullmatch(ref)
    if bad or ".." in ref or "//" in ref or ref.endswith(("/", ".lock")):
        raise ValueError(f"ref {ref!r} is not a valid git branch, tag or commit")
    return ref


def is_public_ip(address: str) -> bool:
    """Return ``True`` only when ``address`` is a globally routable public IP address."""

    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    ip = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None else ip
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        return False
    return bool(
        ip.is_global
        and not (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified
        )
    )


def normalize_git_repository_url(repo: str) -> str:
    """Return the canonical ``https://`` git URL for ``owner/name`` or an ``https://`` URL."""

    if not isinstance(repo, str) or not repo or repo != repo.strip() or len(repo) > _MAX_URL:
        raise ValueError("repo must be a non-empty owner/name or https:// git URL")
    if any(ch.isspace() or ord(ch) < 32 or ch == "\x7f" for ch in repo):
        raise ValueError("repo URL must not contain whitespace or control characters")
    if repo.startswith("https://"):
        u = urlsplit(repo)
        if u.username is not None or u.password is not None:
            raise ValueError("repo URL must not contain embedded username/password credentials")
        if not u.hostname:
            raise ValueError("repo URL must include a hostname")
        if u.query or u.fragment:
            raise ValueError("repo URL must not contain query parameters or fragments")
        return repo.rstrip("/")
    if "://" in repo:
        raise ValueError("repo must be owner/name on GitHub or an https:// git URL")
    if not _OWNER_REPO_RE.fullmatch(name := repo.removesuffix(".git")):
        raise ValueError(f"repo {repo!r} is not owner/name")
    return f"https://github.com/{name}.git"


def validate_git_repository_url(
    repo: str,
    *,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
    resolve_dns: bool = True,
    resolver: DnsResolver | None = None,
) -> str:
    """Validate ``repo`` against the SSRF host allowlist, port restriction, and resolved public IP check."""

    url = normalize_git_repository_url(repo)
    u = urlsplit(url)
    host = (u.hostname or "").rstrip(".").lower()
    if not host:
        raise ValueError("repo URL must include a hostname")
    if u.port not in (None, 443):
        raise ValueError(f"repo URL port {u.port} is not allowed; only HTTPS port 443 is permitted")
    allow = {h.strip().rstrip(".").lower() for h in allowed_hosts if isinstance(h, str) and h.strip()}
    if not allow:
        raise ValueError("allowed_hosts must contain at least one permitted git host")
    if host not in allow:
        raise ValueError(f"git repository host {host!r} is not permitted; allowed hosts: {sorted(allow)}")
    try:
        ipaddress.ip_address(host)
        ips: list[str] = [host]
    except ValueError:
        ips = []
        if resolve_dns:
            try:
                if resolver is not None:
                    ips = list(resolver(host))
                else:
                    infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
                    ips = list(dict.fromkeys(i[4][0] for i in infos if i[4] and isinstance(i[4][0], str)))
            except OSError as exc:
                raise ValueError(f"could not resolve git repository host {host!r}: {exc}") from exc
            if not ips:
                raise ValueError(f"git repository host {host!r} did not resolve to any IP address") from None
    for ip in ips:
        if not is_public_ip(ip):
            raise ValueError(f"git repository host {host!r} resolved to non-public IP address {ip!r} (SSRF blocked)")
    return url
