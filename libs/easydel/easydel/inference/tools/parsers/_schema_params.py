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

"""Shared tool-schema lookup and parameter coercion for XML-style tool parsers."""

from __future__ import annotations

import ast
import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from eformer.loggings import get_logger
from jsonschema import validators
from jsonschema.exceptions import ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from ...openai_api_modules import ToolDefinition

logger = get_logger(__name__)

_MAX_LOSSLESS_DECIMAL_EXPONENT = 308
_MAX_SCHEMA_RECURSION_DEPTH = 128
_STRING_TYPES = frozenset({"string", "str", "text", "varchar", "char", "enum"})
_BOOL_TYPES = frozenset({"boolean", "bool", "binary"})
_INT_PREFIXES = ("int", "uint", "long", "short", "unsigned")
_JSON_VALUE_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number", dict: "object", list: "array"}
_EVAL_ERRORS = (SyntaxError, ValueError, TypeError, InvalidOperation, OverflowError, RecursionError, MemoryError)


def _find_tool_params(
    func_name: str | None, tools: list[ToolDefinition] | None, *, require_fn_type: bool
) -> dict | None:
    if not tools or func_name is None:
        return None
    for tool in tools:
        if require_fn_type and getattr(tool, "type", None) != "function":
            continue
        if (fn := getattr(tool, "function", None)) is not None and getattr(fn, "name", None) == func_name:
            params = getattr(fn, "parameters", None)
            return params if isinstance(params, dict) else {}
    return None


def get_arguments_config(func_name: str, tools: list[ToolDefinition] | None) -> dict:
    """Return the parameter schema properties (or raw parameters dict) for *func_name*."""
    if (params := _find_tool_params(func_name, tools, require_fn_type=True)) is None:
        return {}
    if "properties" in params:
        return params["properties"] if isinstance(params["properties"], dict) else {}
    return params


def lookup_tool_properties(func_name: str | None, tools: list[ToolDefinition] | None) -> dict[str, Any]:
    """Return the ``properties`` mapping of *func_name*'s parameter schema, or ``{}``."""
    params = _find_tool_params(func_name, tools, require_fn_type=False)
    return params["properties"] if (params and isinstance(params.get("properties"), dict)) else {}


def _union_param_types(schema: dict) -> set[str]:
    declared = schema.get("type", [])
    types = {declared} if isinstance(declared, str) else {t for t in declared if isinstance(t, str)}
    if "type" not in schema:
        values = list(schema.get("enum", [])) + ([schema["const"]] if "const" in schema else [])
        types.update(_JSON_VALUE_TYPES.get(type(value), "string") for value in values)
    for keyword in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(keyword, []):
            if isinstance(branch, dict):
                types.update(_union_param_types(branch))
    return {t.strip().lower() for t in types} or {"string"}


def _param_value_has_type(value: Any, param_type: str) -> bool:
    param_type = param_type.strip().lower()
    if param_type == "null":
        return value is None
    if param_type in _STRING_TYPES:
        return isinstance(value, str)
    if param_type.startswith(_INT_PREFIXES):
        return type(value) is int or (type(value) is float and value.is_integer())
    if param_type.startswith(("num", "float")):
        return type(value) in (int, float)
    if param_type in _BOOL_TYPES:
        return type(value) is bool
    if param_type == "object" or param_type.startswith("dict"):
        return isinstance(value, dict)
    if param_type in {"array", "arr"} or param_type.startswith("list"):
        return isinstance(value, list)
    return False


def _matches_union_constraints(value: Any, schema: dict | bool) -> bool:
    """Validate complete JSON-Schema branch membership using exact decimal numbers."""
    if isinstance(schema, bool):
        return schema

    def exact_numbers(obj: Any, depth: int = 0) -> Any:
        if depth > _MAX_SCHEMA_RECURSION_DEPTH:
            raise ValueError("JSON nesting depth exceeds bound")
        if type(obj) is float:
            return Fraction(str(obj))
        if isinstance(obj, list):
            return [exact_numbers(item, depth + 1) for item in obj]
        if isinstance(obj, dict):
            return {key: exact_numbers(item, depth + 1) for key, item in obj.items()}
        return obj

    def declared_types(node: Any, depth: int = 0):
        if depth > _MAX_SCHEMA_RECURSION_DEPTH:
            return
        if isinstance(node, dict):
            declared = node.get("type", [])
            yield from ([declared] if isinstance(declared, str) else (k for k in declared if isinstance(k, str)))
            for child in node.values():
                yield from declared_types(child, depth + 1)
        elif isinstance(node, list):
            for child in node:
                yield from declared_types(child, depth + 1)

    def has_type(instance: Any, kind: str) -> bool:
        if isinstance(instance, Fraction):
            instance = 1 if instance.denominator == 1 else 1.5
        return _param_value_has_type(instance, kind)

    base = validators.validator_for(schema)
    checker = base.TYPE_CHECKER.redefine_many(
        {
            kind: lambda _c, inst, kind=kind: has_type(inst, kind)
            for kind in {"integer", "number", *declared_types(schema)}
        }
    )
    try:
        validators.extend(base, type_checker=checker)(exact_numbers(schema), registry=Registry()).validate(
            exact_numbers(value)
        )
    except (ValidationError, Unresolvable, ValueError, RecursionError):
        return False
    return True


def _lossless_json_value(value: Any, depth: int = 0) -> Any:
    if depth > _MAX_SCHEMA_RECURSION_DEPTH:
        raise ValueError("JSON nesting depth exceeds bound")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Nonfinite JSON number")
        if value.is_zero():
            return 0
        if abs(value.adjusted()) > _MAX_LOSSLESS_DECIMAL_EXPONENT:
            raise ValueError("JSON number exponent exceeds lossless bound")
        if value == value.to_integral_value():
            return int(value)
        converted = float(value)
        if Decimal(str(converted)) != value:
            raise ValueError("JSON number would lose precision")
        return converted
    if isinstance(value, list):
        return [_lossless_json_value(member, depth + 1) for member in value]
    if isinstance(value, dict):
        return {key: _lossless_json_value(member, depth + 1) for key, member in value.items()}
    return value


def _convert_union_param_value(value: str, schema: dict, param_name: str, func_name: str) -> Any:
    types = _union_param_types(schema)
    if value.lower() == "null":
        return None if "null" in types and _matches_union_constraints(None, schema) else value
    for param_type in sorted(types):
        if (
            param_type == "null"
            or param_type in _STRING_TYPES
            or (param_type in _BOOL_TYPES and value.lower() not in {"true", "false"})
        ):
            continue
        if _param_value_has_type(1, param_type):
            try:
                converted = _lossless_json_value(Decimal(value))
            except _EVAL_ERRORS:
                continue
        elif _param_value_has_type({}, param_type) or _param_value_has_type([], param_type):
            try:
                converted = _lossless_json_value(
                    json.loads(value, parse_int=Decimal, parse_float=Decimal, parse_constant=Decimal)
                )
            except (json.JSONDecodeError, *_EVAL_ERRORS):
                source = value.strip()
                try:
                    expr = ast.parse(source, mode="eval")
                    for node in ast.walk(expr):
                        if isinstance(node, ast.Constant) and type(node.value) is float:
                            node.value = _lossless_json_value(Decimal(ast.get_source_segment(source, node)))
                    converted = ast.literal_eval(expr)
                except _EVAL_ERRORS:
                    continue
        else:
            converted = convert_param_value(value, param_name, {param_name: {"type": param_type}}, func_name)
        if _param_value_has_type(converted, param_type) and _matches_union_constraints(converted, schema):
            return converted
    return value


def convert_param_value(param_value: str, param_name: str, param_config: dict, func_name: str) -> Any:
    """Coerce a raw string parameter value to its schema-defined Python type."""
    schema = param_config.get(param_name)
    if isinstance(schema, dict) and ("anyOf" in schema or "oneOf" in schema or isinstance(schema.get("type"), list)):
        return _convert_union_param_value(param_value, schema, param_name, func_name)
    is_null = param_value.lower() == "null"
    if isinstance(schema, dict) and schema.get("nullable") is True and is_null:
        return None
    if param_name not in param_config:
        return None if is_null else param_value
    if isinstance(schema, dict) and "type" in schema:
        param_type = str(schema["type"]).strip().lower()
    else:
        return None if is_null else param_value
    if param_type == "null":
        return None if is_null else param_value
    if param_type in _STRING_TYPES:
        return param_value
    if is_null:
        return None
    if param_type.startswith(_INT_PREFIXES):
        try:
            return int(param_value)
        except (ValueError, TypeError):
            return param_value
    if param_type.startswith(("num", "float")):
        try:
            fval = float(param_value)
            return fval if fval - int(fval) != 0 else int(fval)
        except (ValueError, TypeError, OverflowError):
            return param_value
    if param_type in _BOOL_TYPES:
        return param_value.lower() == "true"
    if param_type in {"object", "array", "arr"} or param_type.startswith(("dict", "list")):
        try:
            return json.loads(param_value)
        except (json.JSONDecodeError, TypeError, ValueError, RecursionError, MemoryError):
            pass
    try:
        return ast.literal_eval(param_value)
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        return param_value
