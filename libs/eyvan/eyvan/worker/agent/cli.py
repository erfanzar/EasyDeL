# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cell-agent process entry point."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from eyvan.capacity.providers.gcp.runtime.profile import GcpNativeRuntimeProfileStore
from eyvan.config import EyvanSettings
from eyvan.identity.mtls import server_ssl_options
from eyvan.worker.agent.app import create_agent_app
from eyvan.worker.identity import agent_workload_identity, describe_agent_workload_identity

_AGENT_LOOPBACK_BINDS = frozenset({"127.0.0.1", "::1"})


def _validate_unauthenticated_bind(host: str, allow_unauthenticated: bool) -> None:
    """Reject unauthenticated agents unless they listen on literal loopback."""

    if allow_unauthenticated and host not in _AGENT_LOOPBACK_BINDS:
        raise ValueError(
            "--allow-unauthenticated and EYVAN_AGENT_ALLOW_UNAUTHENTICATED are only "
            "permitted with --host 127.0.0.1 or --host ::1"
        )


def _settings_for_runtime_profile(profile_path: Path | None) -> EyvanSettings:
    """Resolve owner-only native settings or ordinary environment-backed settings."""

    if profile_path is None:
        return EyvanSettings.from_env()
    return EyvanSettings.from_gcp_native_runtime_profile(GcpNativeRuntimeProfileStore(profile_path).load())


def _allow_unauthenticated_from_env() -> bool:
    """Resolve the explicit EYVAN_AGENT_ALLOW_UNAUTHENTICATED opt-out."""

    raw = os.getenv("EYVAN_AGENT_ALLOW_UNAUTHENTICATED")
    return raw is not None and raw.lower() in {"1", "true", "yes", "on"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an Eyvan cell agent")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8090, type=int)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--runtime-profile", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        default=_allow_unauthenticated_from_env(),
        help="run without bearer authentication (local development only); "
        "also enabled via EYVAN_AGENT_ALLOW_UNAUTHENTICATED=1",
    )
    args = parser.parse_args()
    _validate_unauthenticated_bind(args.host, args.allow_unauthenticated)

    import uvicorn

    from eyvan._internal.access_logging import uvicorn_log_config

    settings = _settings_for_runtime_profile(args.runtime_profile)
    identity = agent_workload_identity(settings)
    logging.getLogger(__name__).info("Eyvan cell agent %s", describe_agent_workload_identity(identity))
    ssl_options = server_ssl_options(settings.mutual_tls_server_mode(), settings.mutual_tls_files())
    uvicorn.run(
        create_agent_app(settings=settings, allow_unauthenticated=args.allow_unauthenticated),
        host=args.host,
        port=args.port,
        log_config=uvicorn_log_config(),
        log_level=args.log_level,
        **ssl_options,
    )


if __name__ == "__main__":
    main()
