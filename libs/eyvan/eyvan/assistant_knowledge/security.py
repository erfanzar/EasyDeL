# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Security validators, secret-literal scanning, and SSRF guards for EasyDeL workflows.

This module is pure Python stdlib (zero EasyDeL/JAX imports, zero ``os.environ`` knobs)
and enforces the security invariants shared by the workflow validator, renderer, and
control-plane service:

* Secret-literal scanning over ``environment``, ``elarge_config``, and ``runtime``
  (``repo``, ``extra_packages``, ``extra_dependencies``, ``custom_setup_script``,
  ``python_hooks[*].inputs``, and ``python_hooks[*].input_schema[*].default``).
* Strict Python dotted-module and ``module:attr`` entrypoint validation (no ``eval``/``exec``).
* SSRF-safe ``https://`` Git repository URL validation with explicit host allowlist and
  resolved-IP checks blocking loopback, RFC1918, link-local, metadata, and private ranges.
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

PYTHON_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
HOOK_ENTRYPOINT_RE = re.compile(
    r"^(?P<module>[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)"
    r":(?P<attr>[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)$"
)
ENV_PLACEHOLDER_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]*$")
_MAX_IDENTIFIER_LENGTH = 256
_MAX_URL_LENGTH = 1024

#: Environment variable names that must travel via ``secret_mounts``, never plaintext ``environment``.
SENSITIVE_ENV_NAMES: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "EYVAN_API_KEY",
        "EYVAN_TOKEN",
        "EYVAN_TRACK_TOKEN",
        "GEMINI_API_KEY",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GITLAB_TOKEN",
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "OPENAI_API_KEY",
        "PRIME_API_KEY",
        "WANDB_API_KEY",
    }
)

_SENSITIVE_ENV_SUFFIXES: tuple[str, ...] = (
    "_TOKEN",
    "_API_KEY",
    "_SECRET",
    "_SECRET_KEY",
    "_PASSWORD",
    "_PRIVATE_KEY",
    "_ACCESS_KEY",
)

#: Known credential / API-key literal prefixes blocked across env vars, YAML values, and repo URLs.
SECRET_TOKEN_PREFIXES: tuple[str, ...] = (
    "hf_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "sk-",
    "AIza",
    "wandb_",
    "eyv_",
    "glpat-",
    "AKIA",
    "xoxb-",
    "xoxp-",
    "-----BEGIN ",
)

#: Explicit eLarge YAML paths that hold credentials and must never carry plaintext literals.
BLOCKED_YAML_SECRET_PATHS: frozenset[str] = frozenset(
    {
        "esurge.distributed.distributed_auth_token",
        "mixture.save.hub_token",
        "serve.admin_key",
        "serve.replicas.auth_token",
        "serve_replica.auth_token",
    }
)

_SENSITIVE_YAML_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "admin_key",
        "api_key",
        "auth_token",
        "bearer_token",
        "hub_token",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "secret_key",
        "token",
    }
)

_SENSITIVE_YAML_SUFFIXES: tuple[str, ...] = (
    "_token",
    "_api_key",
    "_secret",
    "_secret_key",
    "_password",
    "_private_key",
)

#: NLP special-token configuration keys ending in ``_token`` that are NOT credentials.
_NON_SECRET_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "audio_token",
        "bos_token",
        "cls_token",
        "eos_token",
        "image_token",
        "mask_token",
        "pad_token",
        "reasoning_end_token",
        "reasoning_start_token",
        "sep_token",
        "stop_token",
        "think_end_token",
        "think_start_token",
        "tool_call_end_token",
        "tool_call_start_token",
        "unk_token",
        "video_token",
    }
)

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

_URL_CANDIDATE_RE = re.compile(r"(?:git\+)?[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>`()\[\]{};]+")
_INLINE_TOKEN_PREFIXES: tuple[str, ...] = tuple(p for p in SECRET_TOKEN_PREFIXES if p != "-----BEGIN ")
_INLINE_TOKEN_PREFIX_RE = re.compile(
    r"(?<!\$\{)(?<![A-Za-z0-9_$-])("
    + "|".join(re.escape(prefix) for prefix in _INLINE_TOKEN_PREFIXES)
    + r")[A-Za-z0-9_./+=-]{3,}"
)

SecretFinding = dict[str, str]
DnsResolver = Callable[[str], Sequence[str]]


def is_env_placeholder(value: Any) -> bool:
    """Return ``True`` when ``value`` is a ``${ENV_VAR}`` placeholder reference."""

    return isinstance(value, str) and bool(ENV_PLACEHOLDER_RE.fullmatch(value.strip()))


def _matching_token_prefix(value: str) -> str | None:
    stripped = value.strip()
    if stripped.lower().startswith("bearer "):
        stripped = stripped[7:].strip()
    for prefix in SECRET_TOKEN_PREFIXES:
        if stripped.startswith(prefix):
            return prefix
    return None


def _find_inline_token_prefix(text: str) -> str | None:
    """Detect a known secret token prefix embedded inside free-form text or a shell script."""

    if "-----BEGIN " in text:
        return "-----BEGIN "
    match = _INLINE_TOKEN_PREFIX_RE.search(text)
    return match.group(1) if match is not None else None


def _is_sensitive_env_name(name: str) -> bool:
    upper = name.strip().upper()
    return upper in SENSITIVE_ENV_NAMES or any(upper.endswith(suffix) for suffix in _SENSITIVE_ENV_SUFFIXES)


def _is_sensitive_yaml_key(key: str) -> bool:
    lower = key.strip().lower()
    if lower in _NON_SECRET_TOKEN_KEYS:
        return False
    if lower in _SENSITIVE_YAML_EXACT_KEYS:
        return True
    return any(lower.endswith(suffix) for suffix in _SENSITIVE_YAML_SUFFIXES)


def _normalize_yaml_path_for_blocklist(path_parts: Sequence[str]) -> str:
    """Strip wrapper prefixes (``config``, ``elarge_model``, ``elm``, ``actions[i]``) for blocklist matching."""

    cleaned = [part for part in path_parts if not part.startswith("[")]
    if cleaned and cleaned[0] in {"config", "elarge_model", "elm"}:
        cleaned = cleaned[1:]
    if cleaned and cleaned[0] == "actions":
        cleaned = cleaned[1:]
    return ".".join(cleaned)


def _format_path(parts: Sequence[str]) -> str:
    out = ""
    for part in parts:
        if part.startswith("["):
            out += part
        else:
            out = f"{out}.{part}" if out else part
    return out


def scan_environment_secrets(environment: Mapping[str, Any] | None) -> list[SecretFinding]:
    """Scan plaintext ``environment`` mappings for sensitive names or credential token prefixes."""

    if not environment:
        return []
    findings: list[SecretFinding] = []
    for raw_key in sorted(environment, key=str):
        key = str(raw_key)
        value = environment[raw_key]
        if value is None:
            continue
        text = str(value)
        if not text.strip():
            continue
        if _is_sensitive_env_name(key):
            findings.append(
                {
                    "code": "secret_env_name",
                    "path": f"environment.{key}",
                    "message": (
                        f"Environment variable {key!r} looks like a secret and must not be stored in plaintext "
                        "environment."
                    ),
                    "remediation": f"Move {key!r} to secret_mounts using a secret:// reference instead.",
                }
            )
            continue
        prefix = _matching_token_prefix(text)
        if prefix is not None:
            findings.append(
                {
                    "code": "secret_token_prefix",
                    "path": f"environment.{key}",
                    "message": (
                        f"Environment variable {key!r} contains a value with secret token prefix {prefix!r}."
                    ),
                    "remediation": f"Remove the literal secret and bind {key!r} through secret_mounts.",
                }
            )
    return findings


def scan_elarge_config_secrets(elarge_config: Mapping[str, Any] | None) -> list[SecretFinding]:
    """Recursively scan an ``eLarge`` config mapping for plaintext secret literals.

    ``${ENV_VAR}`` placeholders are allowed on sensitive YAML paths so workflows can
    reference secret mounts without storing raw credentials.
    """

    if not elarge_config:
        return []
    findings: list[SecretFinding] = []

    def _walk(node: Any, parts: list[str]) -> None:
        if isinstance(node, Mapping):
            for raw_key in sorted(node, key=str):
                key = str(raw_key)
                value = node[raw_key]
                next_parts = [*parts, key]
                norm_path = _normalize_yaml_path_for_blocklist(next_parts)
                display_path = _format_path(next_parts)
                if isinstance(value, str):
                    stripped = value.strip()
                    if not stripped:
                        continue
                    if is_env_placeholder(stripped):
                        continue
                    if norm_path in BLOCKED_YAML_SECRET_PATHS:
                        findings.append(
                            {
                                "code": "secret_yaml_path",
                                "path": display_path,
                                "message": (
                                    f"YAML field {display_path!r} must not contain a plaintext secret literal."
                                ),
                                "remediation": (
                                    f"Omit {display_path!r} or use a ${{ENV_VAR}} placeholder backed by secret_mounts."
                                ),
                            }
                        )
                        continue
                    if _is_sensitive_yaml_key(key):
                        findings.append(
                            {
                                "code": "secret_yaml_key",
                                "path": display_path,
                                "message": (
                                    f"YAML key {display_path!r} looks like a credential and must not carry a "
                                    "plaintext literal."
                                ),
                                "remediation": (
                                    f"Replace the literal at {display_path!r} with a ${{ENV_VAR}} placeholder and "
                                    "bind the value via secret_mounts."
                                ),
                            }
                        )
                        continue
                    prefix = _matching_token_prefix(stripped)
                    if prefix is not None:
                        findings.append(
                            {
                                "code": "secret_token_prefix",
                                "path": display_path,
                                "message": (
                                    f"YAML value at {display_path!r} starts with secret token prefix {prefix!r}."
                                ),
                                "remediation": "Remove the credential literal and inject it via secret_mounts.",
                            }
                        )
                elif isinstance(value, Mapping | list | tuple):
                    _walk(value, next_parts)
        elif isinstance(node, list | tuple):
            for idx, item in enumerate(node):
                next_parts = [*parts, f"[{idx}]"]
                if isinstance(item, str):
                    stripped = item.strip()
                    if stripped and not is_env_placeholder(stripped):
                        prefix = _matching_token_prefix(stripped)
                        if prefix is not None:
                            display_path = _format_path(next_parts)
                            findings.append(
                                {
                                    "code": "secret_token_prefix",
                                    "path": display_path,
                                    "message": (
                                        f"YAML value at {display_path!r} starts with secret token prefix {prefix!r}."
                                    ),
                                    "remediation": "Remove the credential literal and inject it via secret_mounts.",
                                }
                            )
                elif isinstance(item, Mapping | list | tuple):
                    _walk(item, next_parts)

    _walk(elarge_config, [])
    return findings


def _url_has_embedded_credentials(raw_url: str) -> bool:
    candidate = raw_url.strip()
    if candidate.startswith("git+"):
        candidate = candidate[4:]
    if "://" not in candidate:
        return False
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    return parsed.username is not None or parsed.password is not None


def _text_has_embedded_url_credentials(text: str) -> bool:
    """Return ``True`` if any URL inside ``text`` embeds ``username[:password]@`` credentials."""

    if "://" not in text:
        return False
    for match in _URL_CANDIDATE_RE.finditer(text):
        if _url_has_embedded_credentials(match.group(0)):
            return True
    return False


def scan_extra_packages_secrets(
    extra_packages: Sequence[Any] | None,
    *,
    runtime_repo: str | None = None,
) -> list[SecretFinding]:
    """Scan ``runtime.repo`` and ``extra_packages`` URLs/specs for embedded credentials or token prefixes."""

    findings: list[SecretFinding] = []
    if isinstance(runtime_repo, str) and runtime_repo.strip():
        if _url_has_embedded_credentials(runtime_repo):
            findings.append(
                {
                    "code": "secret_repo_credentials",
                    "path": "runtime.repo",
                    "message": "Git repository URL in runtime.repo must not embed username/password credentials.",
                    "remediation": "Remove embedded credentials from the URL and authenticate via secret_mounts.",
                }
            )
    if not extra_packages:
        return findings

    for idx, raw_pkg in enumerate(extra_packages):
        if not isinstance(raw_pkg, Mapping):
            continue
        pkg_prefix = f"runtime.extra_packages[{idx}]"
        repo = raw_pkg.get("repo")
        if isinstance(repo, str) and repo.strip():
            if _url_has_embedded_credentials(repo):
                findings.append(
                    {
                        "code": "secret_repo_credentials",
                        "path": f"{pkg_prefix}.repo",
                        "message": (
                            f"Package repo URL at {pkg_prefix}.repo must not embed username/password credentials."
                        ),
                        "remediation": (
                            "Strip credentials from the URL and set auth_secret_mount to a secret_mounts key instead."
                        ),
                    }
                )
            elif (tok := _matching_token_prefix(repo)) is not None:
                findings.append(
                    {
                        "code": "secret_token_prefix",
                        "path": f"{pkg_prefix}.repo",
                        "message": f"Package repo at {pkg_prefix}.repo contains secret token prefix {tok!r}.",
                        "remediation": "Use a clean repository URL with auth_secret_mount.",
                    }
                )
        pkg_spec = raw_pkg.get("package_spec")
        if isinstance(pkg_spec, str) and pkg_spec.strip():
            if "://" in pkg_spec:
                for token in pkg_spec.split():
                    if "://" in token and _url_has_embedded_credentials(token):
                        findings.append(
                            {
                                "code": "secret_repo_credentials",
                                "path": f"{pkg_prefix}.package_spec",
                                "message": (
                                    f"Package spec at {pkg_prefix}.package_spec must not embed URL credentials."
                                ),
                                "remediation": "Remove embedded credentials from package_spec.",
                            }
                        )
                        break
            if (tok := _matching_token_prefix(pkg_spec)) is not None:
                findings.append(
                    {
                        "code": "secret_token_prefix",
                        "path": f"{pkg_prefix}.package_spec",
                        "message": f"Package spec at {pkg_prefix}.package_spec starts with secret prefix {tok!r}.",
                        "remediation": "Remove the literal secret from package_spec.",
                    }
                )
    return findings


def _scan_structured_secret_value(
    value: Any,
    parts: list[str],
    findings: list[SecretFinding],
    *,
    key_name: str | None = None,
    subject_label: str,
) -> None:
    """Recursively scan a structured hook value for sensitive key names, URL creds, and token prefixes."""

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or is_env_placeholder(stripped):
            return
        display_path = _format_path(parts)
        if key_name is not None and _is_sensitive_yaml_key(key_name):
            findings.append(
                {
                    "code": "secret_yaml_key",
                    "path": display_path,
                    "message": (
                        f"{subject_label} {display_path!r} looks like a credential and must not carry a "
                        "plaintext literal."
                    ),
                    "remediation": (
                        f"Replace the literal at {display_path!r} with a ${{ENV_VAR}} placeholder and "
                        "bind the value via secret_mounts."
                    ),
                }
            )
            return
        if _text_has_embedded_url_credentials(stripped):
            findings.append(
                {
                    "code": "secret_repo_credentials",
                    "path": display_path,
                    "message": f"{subject_label} {display_path!r} must not embed username/password URL credentials.",
                    "remediation": "Remove embedded credentials from the URL and authenticate via secret_mounts.",
                }
            )
            return
        prefix = _matching_token_prefix(stripped) or _find_inline_token_prefix(stripped)
        if prefix is not None:
            findings.append(
                {
                    "code": "secret_token_prefix",
                    "path": display_path,
                    "message": (
                        f"{subject_label} {display_path!r} contains a value with secret token prefix {prefix!r}."
                    ),
                    "remediation": "Remove the credential literal and inject it via secret_mounts.",
                }
            )
        return

    if isinstance(value, Mapping):
        for raw_key in sorted(value, key=str):
            key = str(raw_key)
            _scan_structured_secret_value(
                value[raw_key],
                [*parts, key],
                findings,
                key_name=key,
                subject_label=subject_label,
            )
        return

    if isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _scan_structured_secret_value(
                item,
                [*parts, f"[{idx}]"],
                findings,
                key_name=None,
                subject_label=subject_label,
            )


def scan_python_hooks_secrets(python_hooks: Sequence[Any] | None) -> list[SecretFinding]:
    """Scan ``runtime.python_hooks[*].inputs`` and ``input_schema[*].default`` for plaintext secrets."""

    if not python_hooks or isinstance(python_hooks, str):
        return []
    findings: list[SecretFinding] = []
    for idx, raw_hook in enumerate(python_hooks):
        if not isinstance(raw_hook, Mapping):
            continue
        hook_parts = ["runtime", "python_hooks", f"[{idx}]"]
        inputs = raw_hook.get("inputs")
        if isinstance(inputs, Mapping):
            _scan_structured_secret_value(
                inputs,
                [*hook_parts, "inputs"],
                findings,
                key_name=None,
                subject_label="Hook input",
            )
        input_schema = raw_hook.get("input_schema")
        if isinstance(input_schema, Sequence) and not isinstance(input_schema, str):
            for field_idx, raw_field in enumerate(input_schema):
                if not isinstance(raw_field, Mapping):
                    continue
                if "default" not in raw_field or raw_field["default"] is None:
                    continue
                field_name_raw = raw_field.get("name")
                field_name = str(field_name_raw) if isinstance(field_name_raw, str) and field_name_raw.strip() else None
                _scan_structured_secret_value(
                    raw_field["default"],
                    [*hook_parts, "input_schema", f"[{field_idx}]", "default"],
                    findings,
                    key_name=field_name,
                    subject_label="Hook input schema default",
                )
    return findings


def scan_custom_setup_script_secrets(custom_setup_script: str | None) -> list[SecretFinding]:
    """Scan ``runtime.custom_setup_script`` for known secret token prefixes and embedded URL credentials."""

    if not isinstance(custom_setup_script, str) or not custom_setup_script.strip():
        return []
    findings: list[SecretFinding] = []
    if _text_has_embedded_url_credentials(custom_setup_script):
        findings.append(
            {
                "code": "secret_repo_credentials",
                "path": "runtime.custom_setup_script",
                "message": (
                    "Custom setup script in runtime.custom_setup_script must not embed "
                    "username/password URL credentials."
                ),
                "remediation": (
                    "Remove embedded URL credentials from custom_setup_script and authenticate via secret_mounts."
                ),
            }
        )
    prefix = _find_inline_token_prefix(custom_setup_script)
    if prefix is not None:
        findings.append(
            {
                "code": "secret_token_prefix",
                "path": "runtime.custom_setup_script",
                "message": (
                    f"Custom setup script in runtime.custom_setup_script contains secret token prefix {prefix!r}."
                ),
                "remediation": (
                    "Remove literal credentials from custom_setup_script and reference secret_mounts env vars instead."
                ),
            }
        )
    return findings


def scan_extra_dependencies_secrets(extra_dependencies: Sequence[Any] | None) -> list[SecretFinding]:
    """Scan ``runtime.extra_dependencies`` entries for embedded URL credentials and secret token prefixes."""

    if not extra_dependencies or isinstance(extra_dependencies, str):
        return []
    findings: list[SecretFinding] = []
    for idx, raw_dep in enumerate(extra_dependencies):
        if not isinstance(raw_dep, str) or not raw_dep.strip():
            continue
        dep = raw_dep.strip()
        dep_path = f"runtime.extra_dependencies[{idx}]"
        if _text_has_embedded_url_credentials(dep):
            findings.append(
                {
                    "code": "secret_repo_credentials",
                    "path": dep_path,
                    "message": f"Dependency at {dep_path} must not embed username/password URL credentials.",
                    "remediation": "Remove embedded URL credentials from extra_dependencies.",
                }
            )
            continue
        prefix = _matching_token_prefix(dep) or _find_inline_token_prefix(dep)
        if prefix is not None:
            findings.append(
                {
                    "code": "secret_token_prefix",
                    "path": dep_path,
                    "message": f"Dependency at {dep_path} contains secret token prefix {prefix!r}.",
                    "remediation": "Remove the literal secret from extra_dependencies.",
                }
            )
    return findings


def scan_workflow_secrets(
    *,
    elarge_config: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> list[SecretFinding]:
    """Run all workflow secret scanners and return combined deterministic findings."""

    findings: list[SecretFinding] = []
    findings.extend(scan_environment_secrets(environment))
    findings.extend(scan_elarge_config_secrets(elarge_config))
    if isinstance(runtime, Mapping):
        extra_packages = runtime.get("extra_packages")
        runtime_repo = runtime.get("repo")
        findings.extend(
            scan_extra_packages_secrets(
                extra_packages if isinstance(extra_packages, Sequence) and not isinstance(extra_packages, str) else None,
                runtime_repo=runtime_repo if isinstance(runtime_repo, str) else None,
            )
        )
        python_hooks = runtime.get("python_hooks")
        findings.extend(
            scan_python_hooks_secrets(
                python_hooks if isinstance(python_hooks, Sequence) and not isinstance(python_hooks, str) else None
            )
        )
        custom_setup_script = runtime.get("custom_setup_script")
        findings.extend(
            scan_custom_setup_script_secrets(
                custom_setup_script if isinstance(custom_setup_script, str) else None
            )
        )
        extra_dependencies = runtime.get("extra_dependencies")
        findings.extend(
            scan_extra_dependencies_secrets(
                extra_dependencies
                if isinstance(extra_dependencies, Sequence) and not isinstance(extra_dependencies, str)
                else None
            )
        )
    return findings


# --------------------------------------------------------------------------- identifiers


def _validate_dotted_identifier(value: str, *, label: str, forbid_dunder: bool = False) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{label} must be a non-empty string of at most {_MAX_IDENTIFIER_LENGTH} characters")
    if not PYTHON_MODULE_RE.fullmatch(value):
        raise ValueError(f"{label} {value!r} is not a valid dotted Python identifier")
    for segment in value.split("."):
        if keyword.iskeyword(segment):
            raise ValueError(f"{label} {value!r} contains Python keyword {segment!r}")
        if forbid_dunder and segment.startswith("__") and segment.endswith("__"):
            raise ValueError(f"{label} {value!r} must not reference dunder attribute {segment!r}")
    return value


def validate_python_import(module_path: str) -> str:
    """Validate a dotted Python module import path (e.g. ``my_opt.register``)."""

    return _validate_dotted_identifier(module_path, label="python_import")


def validate_hook_entrypoint(entrypoint: str) -> tuple[str, str]:
    """Validate a strict ``<dotted_module>:<attr_path>`` hook entrypoint.

    Returns:
        ``(module_path, attr_path)`` ready for ``importlib.import_module`` + ``getattr``.
    """

    if not isinstance(entrypoint, str) or not entrypoint or len(entrypoint) > _MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"hook entrypoint must be a non-empty string of at most {_MAX_IDENTIFIER_LENGTH} characters")
    match = HOOK_ENTRYPOINT_RE.fullmatch(entrypoint)
    if match is None:
        raise ValueError(f"hook entrypoint {entrypoint!r} must match '<dotted_module>:<attr_path>'")
    module_path = _validate_dotted_identifier(match.group("module"), label="hook entrypoint module")
    attr_path = _validate_dotted_identifier(match.group("attr"), label="hook entrypoint attribute", forbid_dunder=True)
    return module_path, attr_path


def validate_env_var_name(name: str) -> str:
    """Validate a shell environment variable identifier (used for ``auth_secret_mount``)."""

    if not isinstance(name, str) or not _ENV_VAR_NAME_RE.fullmatch(name):
        raise ValueError(f"environment variable name {name!r} must be a valid shell identifier")
    return name


def validate_git_ref(ref: str) -> str:
    """Validate a git branch, tag, or 40-char commit SHA (rejects option injection and traversal)."""

    if (
        not isinstance(ref, str)
        or not ref
        or len(ref) > 128
        or not _GIT_REF_RE.fullmatch(ref)
        or ".." in ref
        or ref.endswith("/")
        or ref.endswith(".lock")
        or "//" in ref
    ):
        raise ValueError(f"ref {ref!r} is not a valid git branch, tag or commit")
    return ref


# --------------------------------------------------------------------------- SSRF & Git URLs


def is_public_ip(address: str) -> bool:
    """Return ``True`` only when ``address`` is a globally routable public IP address.

    Blocks loopback, RFC1918 private, link-local / cloud metadata (``169.254.169.254``),
    CGNAT (``100.64.0.0/10``), multicast, unspecified, reserved, and IPv4-mapped private IPv6.
    """

    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    if isinstance(parsed, ipaddress.IPv4Address) and parsed in _CGNAT_NETWORK:
        return False
    return bool(
        parsed.is_global
        and not parsed.is_private
        and not parsed.is_loopback
        and not parsed.is_link_local
        and not parsed.is_multicast
        and not parsed.is_reserved
        and not parsed.is_unspecified
    )


def normalize_git_repository_url(repo: str) -> str:
    """Return the canonical ``https://`` git URL for ``owner/name`` or an ``https://`` URL.

    Rejects non-https schemes, whitespace/control characters, and embedded URL credentials.
    """

    if not isinstance(repo, str) or not repo or repo != repo.strip() or len(repo) > _MAX_URL_LENGTH:
        raise ValueError("repo must be a non-empty owner/name or https:// git URL")
    if any(ch.isspace() or ord(ch) < 32 or ch == "\x7f" for ch in repo):
        raise ValueError("repo URL must not contain whitespace or control characters")
    if repo.startswith("https://"):
        parsed = urlsplit(repo)
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("repo URL must not contain embedded username/password credentials")
        if not parsed.hostname:
            raise ValueError("repo URL must include a hostname")
        if parsed.query or parsed.fragment:
            raise ValueError("repo URL must not contain query parameters or fragments")
        return repo.rstrip("/")
    if "://" in repo:
        raise ValueError("repo must be owner/name on GitHub or an https:// git URL")
    name = repo.removesuffix(".git")
    if not _OWNER_REPO_RE.fullmatch(name):
        raise ValueError(f"repo {repo!r} is not owner/name")
    return f"https://github.com/{name}.git"


def _default_dns_resolver(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str) and sockaddr[0] not in addresses:
            addresses.append(sockaddr[0])
    return addresses


def validate_git_repository_url(
    repo: str,
    *,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
    resolve_dns: bool = True,
    resolver: DnsResolver | None = None,
) -> str:
    """Validate ``repo`` against the SSRF host allowlist, port restriction, and resolved public IP check.

    Args:
        repo: ``owner/name`` shorthand or ``https://`` repository URL.
        allowed_hosts: Explicit allowlist of permitted hostnames (defaults to ``("github.com",)``).
        resolve_dns: When ``True``, resolves the hostname and rejects any private/non-public IP.
        resolver: Optional injectable ``(hostname) -> Sequence[str]`` resolver for deterministic tests.

    Returns:
        Canonical ``https://`` repository URL.
    """

    url = normalize_git_repository_url(repo)
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").rstrip(".").lower()
    if not hostname:
        raise ValueError("repo URL must include a hostname")
    if parsed.port not in (None, 443):
        raise ValueError(f"repo URL port {parsed.port} is not allowed; only HTTPS port 443 is permitted")

    normalized_allowlist = {h.strip().rstrip(".").lower() for h in allowed_hosts if isinstance(h, str) and h.strip()}
    if not normalized_allowlist:
        raise ValueError("allowed_hosts must contain at least one permitted git host")
    if hostname not in normalized_allowlist:
        raise ValueError(
            f"git repository host {hostname!r} is not permitted; allowed hosts: {sorted(normalized_allowlist)}"
        )

    # Reject raw non-public IP literals immediately, even if explicitly listed.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        is_literal_ip = False
    else:
        is_literal_ip = True
        if not is_public_ip(hostname):
            raise ValueError(f"git repository host {hostname!r} resolves to a non-public IP address")

    if resolve_dns and not is_literal_ip:
        lookup = resolver or _default_dns_resolver
        try:
            resolved_ips = list(lookup(hostname))
        except OSError as exc:
            raise ValueError(f"could not resolve git repository host {hostname!r}: {exc}") from exc
        if not resolved_ips:
            raise ValueError(f"git repository host {hostname!r} did not resolve to any IP address")
        for ip in resolved_ips:
            if not is_public_ip(ip):
                raise ValueError(
                    f"git repository host {hostname!r} resolved to non-public IP address {ip!r} (SSRF blocked)"
                )

    return url
