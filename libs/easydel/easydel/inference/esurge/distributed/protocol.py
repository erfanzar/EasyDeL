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

"""Config-fingerprint and sampled-token digest hashing for eSurge distributed coordination."""

from __future__ import annotations

import hashlib
import json
import typing as tp
from collections.abc import Mapping


def _canonicalize(value: tp.Any) -> tp.Any:
    """Recursively convert ``value`` into a deterministic JSON-serializable structure."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, set):
        return [_canonicalize(v) for v in sorted(value, key=repr)]
    for method in ("tolist", "item"):
        fn = getattr(value, method, None)
        if callable(fn):
            try:
                return _canonicalize(fn())
            except Exception:
                pass
    return repr(value)


def _hash_payload(payload: tp.Any) -> str:
    encoded = json.dumps(_canonicalize(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def make_config_fingerprint(config: Mapping[str, tp.Any]) -> str:
    """Return a deterministic SHA-256 hex digest of an engine configuration mapping."""
    return _hash_payload(dict(config))


def compute_sampled_digest(req_ids: list[str], sampled_token_ids: list[list[int]]) -> str:
    """Return a SHA-256 hex digest of ``req_ids`` and ``sampled_token_ids`` for lockstep verification."""
    return _hash_payload(
        {"req_ids": [str(r) for r in req_ids], "sampled_token_ids": [[int(t) for t in row] for row in sampled_token_ids]}
    )
