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

"""FunctionGemma tool parser for ``<start_function_call>call:fn{...}<end_function_call>``."""

from __future__ import annotations

import json
import math

from ..abstract_tool import ToolParserManager
from ._engine import RAW_JSON_ERRORS
from ._gemma_engine import GemmaEscapeToolParser
from ._schema_params import lookup_tool_properties

_STRING_SCHEMA_TYPES = frozenset({"string", "str", "text"})


@ToolParserManager.register_module("functiongemma")  # pyright: ignore[reportUntypedClassDecorator]
class FunctionGemmaToolParser(GemmaEscapeToolParser):
    """Tool parser for Google FunctionGemma escape-delimited tool calls."""

    tool_call_start_token = "<start_function_call>"
    tool_call_end_token = "<end_function_call>"
    escape_tokens = ("<escape>", '<|"|>')
    require_closed_in_batch = False
    emit_empty_args_on_first = False

    def _split_top_level(
        self, text: str, separator: str, *, complete_only: bool = False, maxsplit: int = -1
    ) -> list[str]:
        segments, depth_brace, depth_bracket, start, index, active_escape = [], 0, 0, 0, 0, None
        while index < len(text):
            if (matched := self._match_escape_token(text, index)) is not None:
                active_escape = None if active_escape == matched else (active_escape or matched)
                index += len(matched)
                continue
            if active_escape is None:
                ch = text[index]
                if ch == "{":
                    depth_brace += 1
                elif ch == "}":
                    if complete_only and depth_brace == 0 and depth_bracket == 0:
                        segments.append(text[start:index])
                        return segments
                    depth_brace = max(0, depth_brace - 1)
                elif ch == "[":
                    depth_bracket += 1
                elif ch == "]":
                    depth_bracket = max(0, depth_bracket - 1)
                elif ch == separator and depth_brace == 0 and depth_bracket == 0:
                    segments.append(text[start:index])
                    start = index + 1
                    if maxsplit > 0 and len(segments) >= maxsplit:
                        segments.append(text[start:])
                        return segments
            index += 1
        if not complete_only:
            segments.append(text[start:])
        return segments

    @staticmethod
    def _is_string_schema(param_schema: object) -> bool:
        if not isinstance(param_schema, dict):
            return False
        declared = param_schema.get("type")
        types = [declared] if isinstance(declared, str) else (declared if isinstance(declared, list) else [])
        return any(isinstance(k, str) and k.strip().lower() in _STRING_SCHEMA_TYPES for k in types)

    @staticmethod
    def _loads_finite(text: str) -> object:
        parsed = json.loads(text)
        return text if (isinstance(parsed, float) and not math.isfinite(parsed)) else parsed

    def _normalize_argument_value(self, value: str, *, param_schema: dict | None = None) -> object:
        if not (norm := value.strip()):
            return ""
        if norm.startswith('<|"|>') and norm.endswith('<|"|>') and len(norm) >= 10 and '<|"|>' not in norm[5:-5]:
            return norm[5:-5]
        if (
            norm.startswith("<escape>")
            and norm.endswith("<escape>")
            and len(norm) >= 16
            and "<escape>" not in norm[8:-8]
        ):
            inner = norm[8:-8]
            if self._is_string_schema(param_schema):
                return inner
            if inner.startswith('"') and inner.endswith('"'):
                try:
                    if isinstance(parsed_str := json.loads(inner), str):
                        return parsed_str
                except RAW_JSON_ERRORS:
                    pass
            try:
                return self._loads_finite(inner)
            except RAW_JSON_ERRORS:
                return inner
        if norm.startswith("{") and norm.endswith("}"):
            try:
                return json.loads(norm)
            except RAW_JSON_ERRORS:
                return self._parse_arguments(norm[1:-1])
        if norm.startswith("[") and norm.endswith("]"):
            try:
                return json.loads(norm)
            except RAW_JSON_ERRORS:
                return [
                    self._normalize_argument_value(e.strip())
                    for e in self._split_top_level(norm[1:-1], ",")
                    if e.strip()
                ]
        try:
            return self._loads_finite(norm)
        except RAW_JSON_ERRORS:
            return norm

    def _parse_arguments(self, args_str: str, *, param_schemas: dict | None = None) -> dict:
        arguments: dict[str, object] = {}
        for segment in self._split_top_level(args_str, ",") if args_str else ():
            parts = self._split_top_level(segment.strip(), ":", maxsplit=1)
            if len(parts) != 2 or not (key := parts[0].strip()):
                continue
            schema = param_schemas.get(key) if isinstance(param_schemas, dict) else None
            arguments[key] = self._normalize_argument_value(
                parts[1], param_schema=schema if isinstance(schema, dict) else None
            )
        return arguments

    def _parse_complete_args(self, args_str: str, func_name: str, tools: list | None) -> dict:
        return self._parse_arguments(args_str, param_schemas=lookup_tool_properties(func_name, tools))

    def _parse_open_args_prefix(
        self, args_part: str, func_name: str, tools: list | None
    ) -> tuple[str | None, dict | None]:
        segments = self._split_top_level(args_part, ",", complete_only=True)
        current_args = self._parse_arguments(",".join(segments), param_schemas=lookup_tool_properties(func_name, tools))
        return (json.dumps(current_args, ensure_ascii=False)[:-1], current_args) if current_args else (None, None)
