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

"""Shared AST helpers for pythonic tool-call parsers."""

from __future__ import annotations

import ast
import json
from typing import Any

from ...openai_api_modules import DeltaFunctionCall, DeltaToolCall, FunctionCall, ToolCall
from ..utils import stable_json_stream_prefix

_NAME_LITERALS: dict[str, Any] = {"null": None, "true": True, "false": False}
_CLOSING_FOR = {"[": "]", "(": ")", "{": "}", "'": "'", '"': '"'}
_OPENING_FOR = {"]": "[", ")": "(", "}": "{"}


class UnexpectedAstError(Exception):
    """Raised when parsed Python source does not match valid tool-call AST structure."""


def _is_json_constant(value: Any) -> bool:
    return value is None or isinstance(value, bool | int | float | str)


def get_parameter_value(val: ast.expr) -> Any:
    """Extract a JSON-compatible literal value from an AST expression node."""
    if isinstance(val, ast.Constant):
        if not _is_json_constant(val.value):
            raise UnexpectedAstError(f"Unsupported constant literal type: {type(val.value).__name__}")
        return val.value
    if isinstance(val, ast.UnaryOp) and isinstance(val.op, ast.USub | ast.UAdd):
        op = val.operand
        if isinstance(op, ast.Constant) and isinstance(op.value, int | float) and not isinstance(op.value, bool):
            return -op.value if isinstance(val.op, ast.USub) else op.value
        raise UnexpectedAstError("Signed tool call arguments must be numeric literals")
    if isinstance(val, ast.Dict):
        if not all(isinstance(k, ast.Constant) and _is_json_constant(k.value) for k in val.keys):
            raise UnexpectedAstError("Dict tool call arguments must have JSON-compatible literal keys")
        return {k.value: get_parameter_value(v) for k, v in zip(val.keys, val.values, strict=False)}
    if isinstance(val, ast.List):
        return [get_parameter_value(v) for v in val.elts]
    if isinstance(val, ast.Name) and val.id in _NAME_LITERALS:
        return _NAME_LITERALS[val.id]
    raise UnexpectedAstError("Tool call arguments must be literals")


def handle_single_tool(call: ast.Call) -> ToolCall:
    """Convert an ``ast.Call`` with keyword-only literal arguments to a ``ToolCall``."""
    if not isinstance(call.func, ast.Name) or call.args:
        raise UnexpectedAstError("Tool call requires simple function name and keyword-only arguments")
    arguments: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise UnexpectedAstError("Starred keyword arguments are not supported")
        arguments[kw.arg] = get_parameter_value(kw.value)
    try:
        serialized = json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise UnexpectedAstError("Tool call arguments must be JSON-serializable") from exc
    return ToolCall(type="function", function=FunctionCall(name=call.func.id, arguments=serialized))


def parse_pythonic_call_list(source: str) -> list[ToolCall] | None:
    """Strictly parse ``[fn(k=v), ...]`` into ``ToolCall`` items, or return ``None``."""
    if not ((stripped := source.strip()).startswith("[") and stripped.endswith("]")):
        return None
    try:
        module = ast.parse(stripped)
        if len(module.body) != 1 or not isinstance(module.body[0], ast.Expr):
            return None
        parsed = module.body[0].value
        if not isinstance(parsed, ast.List) or not parsed.elts or not all(isinstance(e, ast.Call) for e in parsed.elts):
            return None
        return [handle_single_tool(elt) for elt in parsed.elts]
    except (SyntaxError, ValueError, RecursionError, MemoryError, UnexpectedAstError):
        return None


def _count_top_level_delimiters(segment: str, sep: str) -> tuple[int, int]:
    depth = sep_count = comma_count = 0
    quote, escaped = None, False
    for ch in segment:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in {"'", '"'}:
            quote = ch
        elif ch in {"[", "(", "{"}:
            depth += 1
        elif ch in {"]", ")", "}"}:
            depth = max(0, depth - 1)
        elif depth == 0:
            sep_count += ch == sep
            comma_count += ch == ","
    return sep_count, comma_count


def make_valid_python(text: str) -> tuple[str, str] | None:
    """Append missing closing brackets/quotes to partial Python source, or return ``None``."""
    stack, escaped = [], False
    for idx, ch in enumerate(text):
        if stack and stack[-1][0] in {"'", '"'}:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == stack[-1][0]:
                stack.pop()
        elif ch in _CLOSING_FOR:
            stack.append((ch, idx))
        elif ch in _OPENING_FOR:
            if not stack or stack.pop()[0] != _OPENING_FOR[ch]:
                raise UnexpectedAstError("Mismatched brackets")
    if escaped:
        return None

    in_string = bool(stack and stack[-1][0] in {"'", '"'})
    if not in_string:
        text = text.rstrip()
        if text.endswith(("=", ":")):
            return None
        if text.endswith(",") and (text := text[:-1].rstrip()).endswith(("=", ":")):
            return None

    if stack and stack[-1][0] in ("{", "("):
        sep = ":" if stack[-1][0] == "{" else "="
        if (cnt := _count_top_level_delimiters(text[stack[-1][1] + 1 :], sep))[0] <= cnt[1]:
            return None
    if in_string and len(stack) >= 2 and stack[-2][0] == "{":
        if (cnt := _count_top_level_delimiters(text[stack[-2][1] + 1 : stack[-1][1]], ":"))[0] <= cnt[1]:
            return None
    if len(stack) == 1 and stack[0][0] == "[" and not text.endswith(("[", ")")):
        return None

    added = "".join(_CLOSING_FOR[ch] for ch, _ in reversed(stack))
    return text + added, added


def compute_tool_delta(
    previously_sent_args: str, new_call: ToolCall, index: int, withheld_suffix: str
) -> DeltaToolCall | None:
    """Compute incremental argument delta between *previously_sent_args* and *new_call*."""
    new_args = new_call.function.arguments
    if withheld_suffix:
        if new_args.endswith(withheld_suffix):
            new_args = new_args[: -len(withheld_suffix)]
        new_args = stable_json_stream_prefix(new_args)
    if not previously_sent_args:
        return DeltaToolCall(
            id=new_call.id,
            type="function",
            index=index,
            function=DeltaFunctionCall(name=new_call.function.name, arguments=new_args),
        )
    if not new_args.startswith(previously_sent_args) or not (diff := new_args[len(previously_sent_args) :]):
        return None
    return DeltaToolCall(id=None, index=index, function=DeltaFunctionCall(arguments=diff))
