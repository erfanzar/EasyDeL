# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Redeem short-lived secret capabilities into launch environment values on the cell."""

from __future__ import annotations

import re
import ssl
import typing as tp
import urllib.error
import urllib.request

from eyvan._internal.plane_tls import control_plane_urlopen_options
from eyvan.secrets import MAX_SECRET_BYTES
from eyvan.worker.distributed_environment import is_runtime_owned_environment_name
from eyvan.worker.runtime.http_retry import urlopen_retry

COUNT_ENV = "EYVAN_SECRET_COUNT"
_TIMEOUT_S = 30.0
_MAX_SECRET_BYTES = MAX_SECRET_BYTES
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class SecretMaterializationError(RuntimeError):
    """Raised when a declared secret could not be resolved for a launch."""


def secret_environment_keys(environment: tp.Mapping[str, str]) -> tuple[str, ...]:
    """Return the ``EYVAN_SECRET_*`` scaffolding variables that must not survive into the job."""
    return tuple(sorted(k for k in environment if isinstance(k, str) and k.startswith("EYVAN_SECRET_")))


def _fetch(url: str, token: str, *, options: tp.Mapping[str, ssl.SSLContext] | None = None) -> bytes:
    req = urllib.request.Request(url, method="GET", headers={"X-Eyvan-Secret-Token": token})
    try:
        _, payload = urlopen_retry(req, timeout=_TIMEOUT_S, urlopen_options=options, max_bytes=_MAX_SECRET_BYTES)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise SecretMaterializationError(f"secret fetch refused with HTTP {code}") from None
    except Exception:
        raise SecretMaterializationError("secret fetch could not reach the control plane") from None
    if len(payload) > _MAX_SECRET_BYTES:
        raise SecretMaterializationError(f"secret exceeds the {_MAX_SECRET_BYTES}-byte environment limit")
    return payload


def materialize_secrets(
    environment: tp.Mapping[str, str], *, fetch: tp.Callable[[str, str], bytes] | None = None
) -> dict[str, str]:
    """Resolve every declared secret mount and return the variables the job should see."""
    raw = environment.get(COUNT_ENV, "")
    if not raw:
        return {}
    try:
        if not isinstance(raw, str) or (count := int(raw)) < 0:
            raise ValueError
    except (TypeError, ValueError):
        raise SecretMaterializationError(f"{COUNT_ENV} is not a valid count") from None
    if not count:
        return {}
    opts = control_plane_urlopen_options(environment) if fetch is None else None
    resolve = fetch or (lambda u, t: _fetch(u, t, options=opts))
    resolved: dict[str, str] = {}
    for index in range(count):
        name, url, token = (
            environment.get(f"EYVAN_SECRET_{index}_NAME", ""),
            environment.get(f"EYVAN_SECRET_{index}_URL", ""),
            environment.get(f"EYVAN_SECRET_{index}_TOKEN", ""),
        )
        if not (isinstance(name, str) and isinstance(url, str) and isinstance(token, str)):
            raise SecretMaterializationError(f"secret mount {index} has invalid dispatch fields")
        if not name or not url or not token:
            raise SecretMaterializationError(f"secret mount {index} is missing its name, address, or capability")
        if not _ENVIRONMENT_NAME.fullmatch(name):
            raise SecretMaterializationError("secret mount name is not a valid environment identifier")
        if is_runtime_owned_environment_name(name):
            raise SecretMaterializationError("secret mount name is reserved by Eyvan")
        if name in environment or name in resolved:
            raise SecretMaterializationError("secret mount name collides with an existing environment variable")
        if any(ch in url or ch in token for ch in ("\x00", "\n", "\r")):
            raise SecretMaterializationError(f"secret mount {index} has invalid dispatch fields")
        try:
            value = resolve(url, token)
        except SecretMaterializationError:
            raise
        except Exception:
            raise SecretMaterializationError(f"secret mount {name!r} could not be fetched") from None
        if not isinstance(value, bytes):
            raise SecretMaterializationError(f"secret mount {name!r} returned an invalid payload")
        if len(value) > _MAX_SECRET_BYTES:
            raise SecretMaterializationError(
                f"secret mount {name!r} exceeds the {_MAX_SECRET_BYTES}-byte environment limit"
            )
        try:
            decoded = value.decode()
        except UnicodeDecodeError:
            raise SecretMaterializationError(
                f"secret mount {name!r} is not text and cannot be an environment variable"
            ) from None
        if "\x00" in decoded or "\n" in decoded or "\r" in decoded:
            raise SecretMaterializationError(f"secret mount {name!r} cannot be represented in an environment file")
        resolved[name] = decoded
    return resolved


__all__ = ("COUNT_ENV", "SecretMaterializationError", "materialize_secrets", "secret_environment_keys")
