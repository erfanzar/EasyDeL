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

"""XML parameter-tag tool-call archetype engine."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
    ToolDefinition,
)
from ..abstract_tool import ToolParser
from ..utils import trailing_prefix_len_any
from ._engine import build_delta_message, emit_prose_with_hold, find_earliest_marker, init_cursor_stream
from ._schema_params import convert_param_value, get_arguments_config

_STRING_SCHEMA_TYPES = frozenset({"string", "str", "text"})
_COERCE_FAILED = object()
_ENUM_TYPE_MAP = {
    type(None): "null",
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    dict: "object",
}


def strip_param_newlines(value: str) -> str:
    """Strip at most one leading and one trailing newline, preserving indentation."""
    if value.startswith("\n"):
        value = value[1:]
    return value[:-1] if value.endswith("\n") else value


def extract_quoted_name(name_str: str) -> str:
    """Strip whitespace and matching outer single or double quotes from *name_str*."""
    name_str = name_str.strip()
    if len(name_str) >= 2 and name_str[0] == name_str[-1] and name_str[0] in {'"', "'"}:
        return name_str[1:-1]
    return name_str


def is_valid_xml_func_name(name: str) -> bool:
    """Return ``True`` if *name* is a non-empty XML function name without tag/newline chars."""
    return bool(name and name.strip()) and not any(ch in name for ch in "<>\r\n")


def safe_convert_param_value(param_value: str, param_name: str, param_config: dict, func_name: str) -> Any:
    """Coerce an XML parameter string via ``_schema_params`` without recursion crashes."""
    try:
        return convert_param_value(param_value, param_name, param_config, func_name)
    except (RecursionError, MemoryError):
        return param_value


def generate_xml_tool_call_id() -> str:
    """Generate a 24-hex ``call_...`` identifier used by XML tool parsers."""
    return f"call_{uuid.uuid4().hex[:24]}"


def scan_regex_tag_blocks(
    text: str, prefix: str, open_re: re.Pattern[str], end_token: str
) -> list[tuple[re.Match[str], str]]:
    """Scan complete ``<prefix ...>body</end_token>`` blocks matched by *open_re*."""
    blocks: list[tuple[re.Match[str], str]] = []
    pos = 0
    while (start_idx := text.find(prefix, pos)) != -1:
        if (match := open_re.match(text, start_idx)) is None:
            pos = start_idx + len(prefix)
            continue
        if (end_idx := text.find(end_token, match.end())) == -1:
            break
        blocks.append((match, text[match.end() : end_idx]))
        pos = end_idx + len(end_token)
    return blocks


def _find_next_xml_param(
    text: str,
    pos: int,
    open_limit: int,
    end_limit: int,
    *,
    param_prefix: str,
    param_open_re: re.Pattern[str] | None,
    skip_lt_in_name: bool,
    unquote_name: bool,
) -> tuple[str, str | None, int, int]:
    """Locate the next XML ``<parameter...>`` header; returns ``(status, name, val_start, next_p)``."""
    while pos < open_limit:
        if param_open_re is not None:
            if (match := param_open_re.search(text, pos, open_limit)) is None:
                return "none", None, -1, -1
            name = next((g for g in match.groups() if g), None)
            val_start = match.end()
            next_m = param_open_re.search(text, val_start, end_limit)
            return "ok", name, val_start, (next_m.start() if next_m is not None else -1)
        if (p_start := text.find(param_prefix, pos, open_limit)) == -1:
            return "none", None, -1, -1
        name_start = p_start + len(param_prefix)
        if (gt_idx := text.find(">", name_start, end_limit)) == -1:
            return "unclosed", None, -1, -1
        if skip_lt_in_name and (lt_idx := text.find("<", name_start, gt_idx)) != -1:
            pos = lt_idx
            continue
        raw_name = text[name_start:gt_idx]
        name = extract_quoted_name(raw_name) if unquote_name else raw_name
        val_start = gt_idx + 1
        return "ok", name, val_start, text.find(param_prefix, val_start, end_limit)
    return "none", None, -1, -1


def _earliest_param_terminator(
    text: str,
    val_start: int,
    limit: int,
    param_end: str,
    next_p: int,
    func_end: str | None,
    env_end: str | None,
) -> tuple[int, str] | None:
    """Find the earliest closing tag or next parameter tag after *val_start*."""
    candidates = [
        (idx, kind)
        for idx, kind in (
            (text.find(param_end, val_start, limit), "param_end"),
            (next_p, "next_param"),
            (text.find(func_end, val_start, limit) if func_end else -1, "func_end"),
            (text.find(env_end, val_start, limit) if env_end else -1, "env_end"),
        )
        if idx != -1
    ]
    return min(candidates, key=lambda pair: pair[0]) if candidates else None


def find_tag_skipping_xml_params(
    text: str,
    target_tag: str,
    start: int,
    limit: int,
    *,
    param_prefix: str = "<parameter=",
    param_end: str = "</parameter>",
    func_end: str = "</function>",
    env_end: str | None = None,
    allow_unclosed_param: bool = True,
    param_open_re: re.Pattern[str] | None = None,
    clamp_to_env_end: bool | None = None,
) -> int:
    """Find *target_tag* in ``text[start:limit]`` outside ``<parameter>`` bodies."""
    if (clamp_to_env_end is None and env_end and target_tag == func_end) or clamp_to_env_end:
        if env_end and (close_env := text.find(env_end, start, limit)) != -1:
            limit = close_env
    pos = start
    while pos < limit:
        if (target_idx := text.find(target_tag, pos, limit)) == -1:
            return -1
        status, _, val_start, next_p = _find_next_xml_param(
            text,
            pos,
            target_idx,
            limit,
            param_prefix=param_prefix,
            param_open_re=param_open_re,
            skip_lt_in_name=True,
            unquote_name=False,
        )
        if status == "none":
            return target_idx
        if status == "unclosed":
            return -1
        if (term := _earliest_param_terminator(text, val_start, limit, param_end, next_p, func_end, env_end)) is None:
            return -1
        earliest, kind = term
        if kind == "param_end":
            pos = earliest + len(param_end)
        elif kind == "next_param":
            pos = earliest
        elif not allow_unclosed_param:
            return -1
        elif earliest == target_idx:
            return target_idx
        else:
            pos = earliest + (len(func_end) if kind == "func_end" else len(env_end or ""))
    return -1


def iter_xml_parameters_with_cursor(
    text: str,
    start: int = 0,
    limit: int | None = None,
    *,
    param_prefix: str = "<parameter=",
    param_end: str = "</parameter>",
    is_closed: bool = True,
    param_open_re: re.Pattern[str] | None = None,
    func_end: str | None = None,
    env_end: str | None = None,
    skip_lt_in_name: bool = True,
    unquote_name: bool = False,
) -> tuple[list[tuple[str, str]], int]:
    """Extract completed ``(name, value)`` pairs from ``text[start:limit]`` and return ``(pairs, cursor)``."""
    results: list[tuple[str, str]] = []
    pos, end = start, len(text) if limit is None else limit
    while pos < end:
        status, param_name, val_start, next_p = _find_next_xml_param(
            text,
            pos,
            end,
            end,
            param_prefix=param_prefix,
            param_open_re=param_open_re,
            skip_lt_in_name=skip_lt_in_name,
            unquote_name=unquote_name,
        )
        if status != "ok":
            break
        if (term := _earliest_param_terminator(text, val_start, end, param_end, next_p, func_end, env_end)) is not None:
            earliest, kind = term
            param_value = text[val_start:earliest]
            pos = earliest + len(param_end) if kind == "param_end" else (earliest if kind == "next_param" else end)
        elif is_closed:
            param_value, pos = text[val_start:end], end
        else:
            break
        if param_name is not None:
            results.append((param_name, strip_param_newlines(param_value)))
    return results, pos


def iter_xml_parameters(params_text: str, **kwargs: Any) -> list[tuple[str, str]]:
    """Extract ``(name, value)`` pairs from *params_text*, skipping truncated tags."""
    return iter_xml_parameters_with_cursor(params_text, **kwargs)[0]


def append_xml_arg_delta(
    streamed_args: list[str], tool_deltas: list[DeltaToolCall], tool_index: int, fragment: str
) -> None:
    """Append *fragment* to *tool_index*'s streamed args and merge into *tool_deltas*."""
    while len(streamed_args) <= tool_index:
        streamed_args.append("")
    streamed_args[tool_index] += fragment
    if tool_deltas and tool_deltas[-1].index == tool_index and tool_deltas[-1].function is not None:
        tool_deltas[-1].function.arguments = (tool_deltas[-1].function.arguments or "") + fragment
    else:
        tool_deltas.append(DeltaToolCall(index=tool_index, function=DeltaFunctionCall(arguments=fragment)))


def extract_schema_types(schema: Any) -> list[str]:
    """Collect candidate JSON-Schema type names from a parameter schema."""
    if not isinstance(schema, dict):
        return ["string"]
    types: set[str] = {"null"} if schema.get("nullable") is True else set()
    if isinstance(type_val := schema.get("type"), str):
        types.add(type_val)
    elif isinstance(type_val, list):
        types.update(t for t in type_val if isinstance(t, str))
    if isinstance(enum_vals := schema.get("enum"), list) and enum_vals:
        types.update(_ENUM_TYPE_MAP[type(v)] for v in enum_vals if type(v) in _ENUM_TYPE_MAP)
    for choice_field in ("anyOf", "oneOf", "allOf"):
        if isinstance(choices := schema.get(choice_field), list):
            for choice in choices:
                types.update(extract_schema_types(choice))
    return list(types) or ["string"]


def coerce_scalar_param(
    value: str,
    param_type: str,
    *,
    allow_null: bool = True,
    bool_true: tuple[str, ...] = ("true", "1", "yes", "on"),
    bool_false: tuple[str, ...] = ("false", "0", "no", "off"),
    strict_bool: bool = True,
    fallback_json: bool = False,
    on_error: Any = None,
) -> Any:
    """Coerce *value* to a single JSON-Schema *param_type*, returning *on_error* (or *value*) on failure."""
    fail = value if on_error is None else on_error
    norm, stripped = param_type.strip().lower(), value.strip()
    if stripped.lower() == "null":
        return None if (allow_null and norm not in _STRING_SCHEMA_TYPES) else value
    if norm in _STRING_SCHEMA_TYPES:
        return value
    if norm in ("integer", "int"):
        try:
            return int(stripped)
        except (ValueError, TypeError):
            return fail
    if norm in ("number", "float"):
        try:
            val = float(stripped)
            return fail if not math.isfinite(val) else (val if val != int(val) else int(val))
        except (ValueError, TypeError, OverflowError):
            return fail
    if norm in ("boolean", "bool"):
        lower = stripped.lower()
        return True if lower in bool_true else (False if (lower in bool_false or not strict_bool) else fail)
    if norm in ("object", "array"):
        expected = dict if norm == "object" else list
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, expected) else fail
        except (json.JSONDecodeError, ValueError, RecursionError):
            return fail
    if fallback_json:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return fail
    return fail


def convert_param_with_schema_types(value: str, param_types: list[str]) -> Any:
    """Coerce *value* according to prioritized JSON-Schema type candidates."""
    normalized = [t.strip().lower() for t in param_types]
    if value.strip().lower() == "null":
        return None if "null" in normalized else (value if any(t in normalized for t in _STRING_SCHEMA_TYPES) else None)
    for param_type in (
        "integer",
        "int",
        "number",
        "float",
        "boolean",
        "bool",
        "object",
        "array",
        "string",
        "str",
        "text",
    ):
        if param_type in normalized:
            result = coerce_scalar_param(value, param_type, allow_null=False, on_error=_COERCE_FAILED)
            if result is not _COERCE_FAILED:
                return result
    return value


class XmlFunctionStreamParser(ToolParser):
    """Unified archetype for wrapped and/or bare XML ``<function=...><parameter=...>`` parsers."""

    _allow_bare_functions: bool = True
    _unquote_names: bool = False
    _validate_func_name: bool = True
    _wait_for_body_activity: bool = True
    _eager_open_brace: bool = False
    _skip_params_on_close: bool = True
    _retain_streaming_request: bool = True

    def _init_xml_tokens(
        self,
        *,
        start_token: str,
        end_token: str,
        func_prefix: str,
        func_end: str,
        param_prefix: str,
        param_end: str,
        require_tokenizer: bool = True,
        require_vocab: bool = True,
        vocab_error: str = "XML tool parser could not locate tool call start/end tokens in the tokenizer!",
    ) -> None:
        if require_tokenizer and not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self.tool_call_start_token, self.tool_call_end_token = start_token, end_token
        self.tool_call_prefix, self.function_end_token = func_prefix, func_end
        self.parameter_prefix, self.parameter_end_token = param_prefix, param_end
        self.failed_count: int = 0
        self.tool_call_complete_regex = re.compile(rf"{re.escape(start_token)}(.*?){re.escape(end_token)}", re.DOTALL)
        self.tool_call_start_token_id = self.vocab.get(start_token)
        self.tool_call_end_token_id = self.vocab.get(end_token)
        if require_vocab and (self.tool_call_start_token_id is None or self.tool_call_end_token_id is None):
            raise RuntimeError(vocab_error)
        self._reset_streaming_state()

    def _init_xml_stream_fields(self) -> None:
        self.current_tool_index = self.param_count = self._cursor = 0
        self.is_tool_call_started = self.header_sent = self.current_tool_name_sent = False
        self.in_param = self.in_function = self.json_started = self.json_closed = self._streaming_initialized = False
        self.current_tool_id: str | None = None  # type: ignore[assignment]
        self.current_function_name: str | None = None
        self.current_param_name: str | None = None
        self.current_param_value = self.accumulated_text = ""
        self.accumulated_params: dict[str, Any] = {}
        self.streaming_request: ChatCompletionRequest | None = None
        self.prev_tool_call_arr.clear()
        self.streamed_args_for_tool.clear()

    def _reset_streaming_state(self) -> None:
        self._init_xml_stream_fields()
        self._in_tool_wrapper = False
        self._func_body_start = self._func_param_cursor = -1

    def _open_markers(self) -> tuple[str, ...]:
        return (
            (self.tool_call_start_token, self.tool_call_prefix)
            if self._allow_bare_functions
            else (self.tool_call_start_token,)
        )

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        pairs: list[tuple[str, str | None]] = [(self.tool_call_start_token, self.tool_call_end_token)]
        if self._allow_bare_functions:
            pairs.append((self.tool_call_prefix, self.function_end_token))
        return tuple(pairs)

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            active = self.is_tool_call_started or self._in_tool_wrapper or self.in_function
            return active or trailing_prefix_len_any(current_text[self._cursor :], self._open_markers()) > 0
        return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)

    def _flush_cursor(self, *, suppress: bool) -> str:
        self.streaming_request = None
        pending = "" if suppress else self.accumulated_text[self._cursor :]
        self.accumulated_text, self._cursor = "", 0
        return pending

    @staticmethod
    def _build_batch_result(
        model_output: str, tool_calls: list[ToolCall], content_end: int
    ) -> ExtractedToolCallInformation:
        return ExtractedToolCallInformation(
            tools_called=True, tool_calls=tool_calls, content=model_output[:content_end] if content_end > 0 else None
        )

    def _extract_xml_functions(
        self,
        text: str,
        *,
        prefix: str,
        func_end: str,
        param_prefix: str,
        param_end: str,
        env_end: str | None = None,
        region_closed: bool = True,
        stop_on_unclosed: bool = False,
    ) -> list[tuple[str, str, bool]]:
        """Scan ``<function=name>params</function>`` tuples out of *text*."""
        functions: list[tuple[str, str, bool]] = []
        pos, n = 0, len(text)
        while pos < n and (fn_start := text.find(prefix, pos)) != -1:
            name_start = fn_start + len(prefix)
            gt_idx = text.find(">", name_start)
            lt_idx = text.find("<", name_start, gt_idx if gt_idx != -1 else n)
            if gt_idx == -1 or lt_idx != -1:
                if lt_idx != -1:
                    pos = lt_idx
                    continue
                break
            if not is_valid_xml_func_name(fn_name := text[name_start:gt_idx]):
                pos = gt_idx + 1
                continue
            fn_close = find_tag_skipping_xml_params(
                text,
                func_end,
                gt_idx + 1,
                n,
                param_prefix=param_prefix,
                param_end=param_end,
                func_end=func_end,
                env_end=env_end,
            )
            if fn_close != -1:
                functions.append((fn_name, text[gt_idx + 1 : fn_close], True))
                pos = fn_close + len(func_end)
            elif stop_on_unclosed:
                functions.append((fn_name, text[gt_idx + 1 :], region_closed))
                break
            else:
                tc_close = text.find(env_end, gt_idx + 1) if env_end else -1
                end_pos = tc_close if tc_close != -1 else n
                functions.append((fn_name, text[gt_idx + 1 : end_pos], region_closed or tc_close != -1))
                pos = end_pos + (len(env_end) if (env_end and tc_close != -1) else 0)
        return functions

    def _parse_tagged_function_call(
        self,
        function_call_str: str,
        tools: list[ToolDefinition] | None,
        *,
        param_prefix: str = "<parameter=",
        param_end: str = "</parameter>",
    ) -> ToolCall | None:
        """Parse ``name><parameter=k>v</parameter>...`` into a :class:`ToolCall`."""
        if (end_index := function_call_str.find(">")) == -1 or not is_valid_xml_func_name(
            function_name := function_call_str[:end_index]
        ):
            return None
        param_config = get_arguments_config(function_name, tools)
        param_dict = {
            pname: safe_convert_param_value(pval, pname, param_config, function_name)
            for pname, pval in iter_xml_parameters(
                function_call_str[end_index + 1 :], param_prefix=param_prefix, param_end=param_end
            )
        }
        return ToolCall(
            type="function",
            function=FunctionCall(name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False)),
        )

    def _emit_xml_function_open(self, function_name: str, tool_deltas: list[DeltaToolCall]) -> None:
        self.current_function_name, self.current_tool_id = function_name, generate_xml_tool_call_id()
        self.header_sent = self.current_tool_name_sent = self.in_function = True
        self.json_started = self.json_closed = False
        self.param_count, self.accumulated_params = 0, {}
        while len(self.prev_tool_call_arr) <= self.current_tool_index:
            self.prev_tool_call_arr.append({"name": function_name, "arguments": "{}"})
        self.prev_tool_call_arr[self.current_tool_index] = {"name": function_name, "arguments": "{}"}
        while len(self.streamed_args_for_tool) <= self.current_tool_index:
            self.streamed_args_for_tool.append("")
        tool_deltas.append(
            DeltaToolCall(
                index=self.current_tool_index,
                id=self.current_tool_id,
                function=DeltaFunctionCall(name=function_name, arguments=""),
                type="function",
            )
        )

    def _append_kv_json(self, arg_parts: list[str], param_name: str, converted: Any) -> None:
        if not self.json_started:
            self.json_started = True
            arg_parts.append("{")
        key_json, val_json = json.dumps(param_name, ensure_ascii=False), json.dumps(converted, ensure_ascii=False)
        arg_parts.append(f"{key_json}: {val_json}" if self.param_count == 0 else f", {key_json}: {val_json}")
        self.param_count += 1

    def _close_xml_function(self, arg_parts: list[str], tool_deltas: list[DeltaToolCall]) -> None:
        if not self.json_started:
            self.json_started = True
            arg_parts.append("{")
        arg_parts.append("}")
        tool_idx = self.current_tool_index
        append_xml_arg_delta(self.streamed_args_for_tool, tool_deltas, tool_idx, "".join(arg_parts))
        if tool_idx < len(self.prev_tool_call_arr):
            self.prev_tool_call_arr[tool_idx]["arguments"] = json.dumps(self.accumulated_params, ensure_ascii=False)
        self.in_function = self.header_sent = self.json_started = self.json_closed = False
        self.current_tool_index += 1
        self.param_count, self.accumulated_params = 0, {}

    def _empty_delta_token_check(self, current_text: str, delta_token_ids: Sequence[int]) -> DeltaMessage | None:
        end_token_id = getattr(self, "tool_call_end_token_id", None)
        if delta_token_ids and end_token_id not in delta_token_ids:
            if self.tool_call_complete_regex.findall(current_text) and self.prev_tool_call_arr:
                if current_text.count(self.tool_call_start_token) == current_text.count(self.tool_call_end_token):
                    return DeltaMessage(content="")
            elif not self.is_tool_call_started and current_text:
                return DeltaMessage(content="")
        return None

    def _lookup_stream_param_config(self, func_name: str, tools: list[ToolDefinition] | None) -> dict:
        return get_arguments_config(func_name, tools)

    def _stream_param_coerce_fn(self) -> Callable[[str, str, dict], Any] | None:
        return None

    def _on_function_opened(self) -> None:
        pass

    def _try_open_function(self, current_text: str, limit: int, tool_deltas: list[DeltaToolCall]) -> str:
        name_start = self._cursor + len(self.tool_call_prefix)
        gt_idx = current_text.find(">", name_start, limit)
        candidate = current_text[name_start : gt_idx if gt_idx != -1 else limit]
        if self._validate_func_name and any(ch in candidate for ch in "<\r\n"):
            return "invalid"
        if gt_idx == -1:
            return "incomplete"
        if self._validate_func_name and not is_valid_xml_func_name(candidate):
            return "invalid"
        self._emit_xml_function_open(extract_quoted_name(candidate) if self._unquote_names else candidate, tool_deltas)
        self._func_body_start = self._func_param_cursor = gt_idx + 1
        self._on_function_opened()
        return "opened"

    def _has_body_activity(self, current_text: str, limit: int) -> bool:
        return (
            current_text.find(self.parameter_prefix, self._func_body_start, limit) != -1
            or current_text.find(self.function_end_token, self._func_body_start, limit) != -1
            or (
                self._in_tool_wrapper and current_text.find(self.tool_call_end_token, self._func_body_start, limit) != -1
            )
        )

    def _step_open_function(
        self,
        current_text: str,
        content_parts: list[str],
        tool_deltas: list[DeltaToolCall],
        request: ChatCompletionRequest | None,
    ) -> bool:
        del content_parts, request
        tc_end_cand = current_text.find(self.tool_call_end_token, self._func_body_start) if self._in_tool_wrapper else -1
        search_limit = tc_end_cand if tc_end_cand != -1 else len(current_text)
        fn_close = (
            find_tag_skipping_xml_params(
                current_text,
                self.function_end_token,
                self._func_body_start,
                search_limit,
                param_prefix=self.parameter_prefix,
                param_end=self.parameter_end_token,
                func_end=self.function_end_token,
                env_end=self.tool_call_end_token if self._in_tool_wrapper else None,
            )
            if self._skip_params_on_close
            else current_text.find(self.function_end_token, self._func_body_start, search_limit)
        )
        tc_end = tc_end_cand if (self._in_tool_wrapper and fn_close == -1) else -1
        is_closed = fn_close != -1 or tc_end != -1
        fn_limit = fn_close if fn_close != -1 else (tc_end if tc_end != -1 else len(current_text))

        arg_parts: list[str] = []
        if self._eager_open_brace and not self.json_started:
            self.json_started = True
            arg_parts.append("{")
        tools_def = self.streaming_request.tools if self.streaming_request else None
        param_config = self._lookup_stream_param_config(self.current_function_name or "", tools_def)
        coerce_fn = self._stream_param_coerce_fn()
        pairs, self._func_param_cursor = iter_xml_parameters_with_cursor(
            current_text,
            self._func_param_cursor,
            fn_limit,
            param_prefix=self.parameter_prefix,
            param_end=self.parameter_end_token,
            is_closed=is_closed,
            skip_lt_in_name=self._validate_func_name,
            unquote_name=self._unquote_names,
        )
        for param_name, param_value in pairs:
            self.current_param_name, self.current_param_value = param_name, param_value
            converted = (
                coerce_fn(param_value, param_name, param_config)
                if coerce_fn is not None
                else safe_convert_param_value(param_value, param_name, param_config, self.current_function_name or "")
            )
            self.accumulated_params[param_name] = converted
            self._append_kv_json(arg_parts, param_name, converted)

        if is_closed:
            self._close_xml_function(arg_parts, tool_deltas)
            self._cursor = fn_close + len(self.function_end_token) if fn_close != -1 else tc_end
            if not self._in_tool_wrapper:
                self.is_tool_call_started = False
            return True
        if arg_parts:
            append_xml_arg_delta(self.streamed_args_for_tool, tool_deltas, self.current_tool_index, "".join(arg_parts))
        return False

    def _open_function_at(
        self, current_text: str, fn_idx: int, limit: int, tool_deltas: list[DeltaToolCall]
    ) -> tuple[str, bool]:
        self._cursor = fn_idx
        status = self._try_open_function(current_text, limit, tool_deltas)
        if status != "opened":
            return status, False
        return status, (not self._wait_for_body_activity or self._has_body_activity(current_text, limit))

    def _enter_bare_function(
        self, current_text: str, start_idx: int, content_parts: list[str], tool_deltas: list[DeltaToolCall]
    ) -> bool:
        self._in_tool_wrapper = False
        status, has_activity = self._open_function_at(current_text, start_idx, len(current_text), tool_deltas)
        if status == "invalid":
            content_parts.append(self.tool_call_prefix)
            self._cursor, self.is_tool_call_started = start_idx + len(self.tool_call_prefix), False
            return True
        return has_activity

    def _step_in_wrapper(self, current_text: str, tool_deltas: list[DeltaToolCall]) -> bool:
        fn_idx, tc_end = (
            current_text.find(self.tool_call_prefix, self._cursor),
            current_text.find(self.tool_call_end_token, self._cursor),
        )
        if tc_end != -1 and (fn_idx == -1 or tc_end < fn_idx):
            self._in_tool_wrapper = self.is_tool_call_started = False
            self._cursor = tc_end + len(self.tool_call_end_token)
            return True
        if fn_idx == -1:
            return False
        limit = tc_end if tc_end != -1 else len(current_text)
        status, has_activity = self._open_function_at(current_text, fn_idx, limit, tool_deltas)
        if status == "incomplete":
            if tc_end != -1:
                self._in_tool_wrapper = self.is_tool_call_started = False
                self._cursor = tc_end + len(self.tool_call_end_token)
                return True
            return False
        if status == "invalid":
            name_start = fn_idx + len(self.tool_call_prefix)
            next_lt = current_text.find("<", name_start, limit)
            self._cursor = next_lt if next_lt != -1 else name_start
            return True
        return has_activity

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        """Incrementally parse wrapped and/or bare XML tool calls."""
        del previous_token_ids, current_token_ids
        init_cursor_stream(self, previous_text)
        if request is not None and self._retain_streaming_request:
            self.streaming_request = request
        self.accumulated_text = current_text

        if (
            not delta_text
            and self._cursor >= len(current_text)
            and not self.is_tool_call_started
            and not self._in_tool_wrapper
        ):
            return self._empty_delta_token_check(current_text, delta_token_ids)

        content_parts: list[str] = []
        tool_deltas: list[DeltaToolCall] = []
        open_markers = self._open_markers()

        while True:
            if not self._in_tool_wrapper and not self.in_function:
                if (found := find_earliest_marker(current_text, open_markers, self._cursor)) is None:
                    self._cursor, _ = emit_prose_with_hold(current_text, self._cursor, open_markers, content_parts)
                    break
                start_idx, marker = found
                if start_idx > self._cursor:
                    content_parts.append(current_text[self._cursor : start_idx])
                self.is_tool_call_started = True
                if marker == self.tool_call_start_token:
                    self._in_tool_wrapper, self._cursor = True, start_idx + len(self.tool_call_start_token)
                    continue
                if self._enter_bare_function(current_text, start_idx, content_parts, tool_deltas):
                    continue
                break

            if self._in_tool_wrapper and not self.in_function:
                if self._step_in_wrapper(current_text, tool_deltas):
                    continue
                break

            if self._step_open_function(current_text, content_parts, tool_deltas, request):
                continue
            break

        return build_delta_message("".join(content_parts), tool_deltas)
