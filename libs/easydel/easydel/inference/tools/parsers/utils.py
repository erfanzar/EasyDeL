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

"""Compatibility shim and ``stream_json_calls`` helper for tool parsers."""

from __future__ import annotations

import re
from uuid import uuid4

from ...openai_api_modules import DeltaFunctionCall, DeltaToolCall
from ..utils import (
    consume_space,
    extract_intermediate_diff,
    find_all_indices,
    find_common_prefix,
    find_common_suffix,
    is_complete_json,
    partial_json_loads,
    stable_json_stream_prefix,
)
from ._engine import serialize_arguments

_TRAILING_NUM_RE = re.compile(r"(?<=[ :\[,])(?:[-+0-9.eE]+|Infinity|NaN)$")


def stream_json_calls(calls: list[dict], previous: list[dict], sent: list[str], ids: list[str], complete: bool):
    """Emit every top-level call, keeping stable identities and argument prefixes."""
    deltas: list[DeltaToolCall] = []
    for index, call in enumerate(calls):
        while len(sent) <= index:
            sent.append("")
            ids.append("")
        name = call.get("name")
        if not isinstance(name, str) or not name:
            continue
        first = not ids[index]
        if first:
            ids[index] = f"call_{uuid4().hex}"
        args, fragment = call.get("arguments"), ""
        if args is not None:
            serialized = serialize_arguments(args)
            if complete or index < len(calls) - 1:
                stable = serialized
            elif index < len(previous) and previous[index].get("arguments") is not None:
                stable = find_common_prefix(serialize_arguments(previous[index]["arguments"]), serialized).rstrip('"} ]')
                if not isinstance(args, str):
                    stable = _TRAILING_NUM_RE.sub("", stable)
                if stable and "\ud800" <= stable[-1] <= "\udbff":
                    stable = stable[:-1]
            else:
                stable = ""
            if stable.startswith(sent[index]):
                fragment = stable[len(sent[index]) :]
                sent[index] += fragment
        if first or fragment:
            deltas.append(
                DeltaToolCall(
                    index=index,
                    id=ids[index] if first else None,
                    type="function" if first else None,
                    function=DeltaFunctionCall(name=name if first else None, arguments=fragment or None),
                )
            )
    previous[:] = calls
    return deltas


__all__ = [
    "consume_space",
    "extract_intermediate_diff",
    "find_all_indices",
    "find_common_prefix",
    "find_common_suffix",
    "is_complete_json",
    "partial_json_loads",
    "stable_json_stream_prefix",
    "stream_json_calls",
]
