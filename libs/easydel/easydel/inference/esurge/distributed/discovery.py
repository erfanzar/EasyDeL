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

"""DNS-based service discovery for multi-host eSurge clusters."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class DiscoveryResult:
    """Sorted, deduplicated host list returned by DNS service discovery."""

    hosts: list[str]

    @property
    def world_size(self) -> int:
        return len(self.hosts)

    @property
    def rank_to_host(self) -> dict[int, str]:
        return dict(enumerate(self.hosts))


def _host_sort_key(host: str) -> tuple[int, str]:
    try:
        return (0, f"{int(ipaddress.ip_address(host)):039d}")
    except ValueError:
        return (1, host)


def resolve_service_hosts(
    service_name: str, world_size: int | None = None, *, family: int = socket.AF_UNSPEC
) -> DiscoveryResult:
    """Resolve ``service_name`` into a deterministically sorted, single-family host list."""
    if not service_name or not str(service_name).strip():
        raise ValueError("`distributed_service_name` must be a non-empty DNS name.")
    try:
        entries = socket.getaddrinfo(str(service_name), None, family=family, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Failed to resolve distributed service '{service_name}': {exc}") from exc

    buckets: dict[int, dict[str, None]] = {socket.AF_INET: {}, socket.AF_INET6: {}, 0: {}}
    for entry_family, _socktype, _proto, _canon, sockaddr in entries:
        if sockaddr:
            bucket = buckets.get(entry_family, buckets[0])
            bucket[sockaddr[0]] = None
    v4, v6, other = list(buckets[socket.AF_INET]), list(buckets[socket.AF_INET6]), list(buckets[0])

    if family == socket.AF_INET:
        hosts = v4
    elif family == socket.AF_INET6:
        hosts = v6
    elif v4 and v6:
        hosts = v6 if (world_size is not None and len(v4) != int(world_size) and len(v6) == int(world_size)) else v4
    else:
        hosts = v4 or v6 or other

    hosts.sort(key=_host_sort_key)
    if not hosts:
        raise ValueError(f"No hosts resolved for distributed service '{service_name}'.")
    if world_size is not None and int(world_size) != len(hosts):
        raise ValueError(
            f"Distributed world size mismatch: resolved_hosts={len(hosts)} expected_world_size={int(world_size)} "
            f"service={service_name!r} hosts={hosts}"
        )
    return DiscoveryResult(hosts=hosts)
