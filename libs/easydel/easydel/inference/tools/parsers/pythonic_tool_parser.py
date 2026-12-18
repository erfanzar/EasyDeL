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

"""Pythonic tool parser for ``[fn(arg=val), ...]`` function-call outputs."""

from __future__ import annotations

from ..abstract_tool import ToolParserManager
from ._pythonic_engine import PythonicListToolParser, find_matching_list_end

_find_matching_list_end = find_matching_list_end


@ToolParserManager.register_module("pythonic")  # pyright: ignore[reportUntypedClassDecorator]
class PythonicToolParser(PythonicListToolParser):
    """Tool parser for models emitting bare Python list function invocations."""

    REGEX_TIMEOUT_S = 1.0
    TOOL_CALL_REGEX = None
    default_bot_token = None
    default_eot_token = None
    allow_duplicate_kwargs = True
