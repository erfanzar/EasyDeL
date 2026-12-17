# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Node-local discovery of the control plane a machine already belongs to."""

from __future__ import annotations

import os
import typing as tp
from pathlib import Path

from eyvan._internal.owner_only_store import atomic_write_text
from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
from eyvan.sdk.contexts import (
    DEFAULT_ORG_ID,
    DEFAULT_PROJECT_ID,
    ContextConfigError,
    EyvanContext,
    EyvanContextConfig,
    FileContextStore,
    _encoded_config,
)

NODE_CONTEXT_PATH = Path("/etc/eyvan/node.json")
HEAD_ENVIRONMENT_PATH = "/etc/eyvan/head.env"
NODE_FILE_ENVIRONMENT_VARIABLE = "EYVAN_NODE_FILE"


class NodeContextError(RuntimeError):
    """Raised when node-local discovery finds something it must not guess about."""


def node_context_path(environ: tp.Mapping[str, str] | None = None) -> Path:
    environment = os.environ if environ is None else environ
    return Path(environment.get(NODE_FILE_ENVIRONMENT_VARIABLE) or NODE_CONTEXT_PATH).expanduser()


def head_environment_path(environ: tp.Mapping[str, str] | None = None) -> Path:
    environment = os.environ if environ is None else environ
    configured = environment.get(NODE_FILE_ENVIRONMENT_VARIABLE)
    return Path(HEAD_ENVIRONMENT_PATH) if configured is None else Path(configured).expanduser().parent / "head.env"


def _environment_value(path: Path, name: str) -> str | None:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            key, separator, value = line.partition("=")
            if separator and key.strip() == name:
                return value.strip()
    return None


def write_node_context(environment_path: Path | str, node_path: Path | str, *, fleet: str) -> Path:
    """Record the control plane this node serves from ``EYVAN_PUBLIC_URL``."""

    source = Path(environment_path)
    try:
        public_url = _environment_value(source, "EYVAN_PUBLIC_URL")
    except OSError as exc:
        raise NodeContextError(f"could not read the head environment {source}: {exc}") from exc
    if not public_url:
        raise NodeContextError(f"{source} names no EYVAN_PUBLIC_URL, so this node cannot describe its control plane")
    endpoint = ControlPlaneEndpoint.parse(public_url)
    if endpoint.is_loopback:
        raise NodeContextError(
            f"refusing to record {public_url!r} as this node's control plane: a loopback URL is the signal that "
            "starts a local development plane, and this node already runs the real one"
        )
    context = EyvanContext(fleet=fleet, org_id=DEFAULT_ORG_ID, project_id=DEFAULT_PROJECT_ID, base_url=endpoint.url)
    config = EyvanContextConfig(active_context=fleet, contexts={fleet: context})
    target = Path(node_path)
    return atomic_write_text(target, _encoded_config(config, target), mode=0o644, private_parent=False)


def discover_node_context(environ: tp.Mapping[str, str] | None = None) -> EyvanContext | None:
    target = node_context_path(environ)
    return FileContextStore(target).active() if target.exists() else None


def discover_node_token(endpoint: ControlPlaneEndpoint, environ: tp.Mapping[str, str] | None = None) -> str | None:
    """Return this node's bootstrap credential when ``endpoint`` matches this node's plane."""

    node_context = discover_node_context(environ)
    if node_context is None or node_context.base_url != endpoint.url:
        return None
    source = head_environment_path(environ)
    try:
        return _environment_value(source, "EYVAN_BOOTSTRAP_TOKEN") or None
    except PermissionError as exc:
        raise NodeContextError(
            f"this node's control-plane credential in {source} is not readable by this account; it is readable by "
            "group 'eyvan-head', so log in again to pick up that membership, or run 'newgrp eyvan-head'"
        ) from exc
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise NodeContextError(f"could not read this node's control-plane credential {source}: {exc}") from exc


def discover_node_token_or_warn(
    endpoint: ControlPlaneEndpoint,
    environ: tp.Mapping[str, str] | None = None,
    *,
    warn: tp.Callable[[str], None] | None = None,
) -> str | None:
    try:
        return discover_node_token(endpoint, environ)
    except NodeContextError as error:
        if warn is not None:
            warn(str(error))
        return None


__all__ = (
    "HEAD_ENVIRONMENT_PATH",
    "NODE_CONTEXT_PATH",
    "NODE_FILE_ENVIRONMENT_VARIABLE",
    "ContextConfigError",
    "NodeContextError",
    "discover_node_context",
    "discover_node_token",
    "discover_node_token_or_warn",
    "head_environment_path",
    "node_context_path",
    "write_node_context",
)
