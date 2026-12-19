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

"""Extract API keys exclusively from ``Authorization: Bearer`` or ``X-API-Key`` headers."""

from __future__ import annotations

from collections.abc import Mapping


def _header(headers: Mapping[str, str], name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name), None)


def api_key_from_headers(headers: Mapping[str, str]) -> str | None:
    """Return the API key presented in ``Authorization: Bearer`` or ``X-API-Key``, or ``None``."""
    if authorization := _header(headers, "authorization"):
        scheme, _, token = authorization.strip().partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    if (api_key := _header(headers, "x-api-key")) and api_key.strip():
        return api_key.strip()
    return None
