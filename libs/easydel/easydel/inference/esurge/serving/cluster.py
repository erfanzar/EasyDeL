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

"""Per-host bind addresses and per-launch coordination tokens for multi-host serving."""

from __future__ import annotations

import secrets
import typing as tp

from ._common import format_host_port
from .config import INTERNAL_ADDRESS

_TOKEN_KEY = "easydel/esurge/serving/coordination_token/{port}"


class _KeyValueClient(tp.Protocol):
    def key_value_set(self, key: str, value: str, allow_overwrite: bool = False) -> None: ...
    def blocking_key_value_get(self, key: str, timeout_in_ms: int) -> str: ...


def _distributed_client() -> _KeyValueClient | None:
    from jax._src.distributed import global_state

    return getattr(global_state, "client", None)


def shared_coordination_token(
    control_port: int, *, is_leader: bool, timeout_s: float, client: _KeyValueClient | None = None
) -> str:
    """Publish (leader) or fetch (worker) the ephemeral 256-bit ZMQ coordination token."""
    client = _distributed_client() if client is None else client
    if client is None:
        raise RuntimeError("jax.distributed is not initialized; a multi-host serving world needs it")
    key = _TOKEN_KEY.format(port=int(control_port))
    if is_leader:
        token = secrets.token_urlsafe(32)
        client.key_value_set(key, token, allow_overwrite=False)
        return token
    try:
        return str(client.blocking_key_value_get(key, max(1, int(float(timeout_s) * 1000))))
    except Exception as exc:
        raise RuntimeError(f"the coordination leader did not publish a token within {timeout_s:.0f}s") from exc


def resolve_bind_host(value: str, *, internal_ip: tp.Callable[[], str | None] | None = None) -> str:
    """Resolve a configured bind address; ``internal`` maps to this VM's GCE internal IP."""
    if value != INTERNAL_ADDRESS:
        return value
    if internal_ip is None:
        from eray.gcp import detect_internal_ip as internal_ip
    if address := internal_ip():
        return address
    raise RuntimeError("bind address `internal` needs the GCE metadata server; set an explicit address instead")


def public_urls(
    bind_host: str,
    port: int,
    *,
    internal_ip: tp.Callable[[], str | None] | None = None,
    external_ip: tp.Callable[[], str | None] | None = None,
) -> dict[str, str]:
    """Return reachable ``/v1`` base URLs (``internal`` and optional ``external``) for ``bind_host:port``."""
    if internal_ip is None or external_ip is None:
        from eray.gcp import detect_external_ip, detect_internal_ip

        internal_ip, external_ip = internal_ip or detect_internal_ip, external_ip or detect_external_ip
    wildcard = bind_host in {"0.0.0.0", "::", "[::]", ""}
    internal = (internal_ip() if wildcard else bind_host) or bind_host or "127.0.0.1"
    urls = {"internal": f"http://{format_host_port(internal, port)}/v1"}
    if wildcard and (external := external_ip()):
        urls["external"] = f"http://{format_host_port(external, port)}/v1"
    return urls
