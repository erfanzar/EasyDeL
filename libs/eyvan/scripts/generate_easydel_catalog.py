#!/usr/bin/env python3
# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate the EasyDeL trainer-argument catalog the fleet assistant reads.

The assistant must know every argument of every EasyDeL trainer (names, types,
defaults, help text and the inherited ``TrainingArguments`` base) without the
control plane ever importing EasyDeL or JAX. This script therefore reads the
EasyDeL trainer configuration sources *statically* with :mod:`ast` and writes
``eyvan/assistant_knowledge/easydel_trainers.json``:

    uv run python scripts/generate_easydel_catalog.py            # regenerate
    uv run python scripts/generate_easydel_catalog.py --check    # CI / staleness gate

``--check`` exits 1 when the committed catalog differs from a fresh generation
and exits 0 with a skip message when the EasyDeL source tree is not present
(hosted CI has no EasyDeL checkout). Every run also validates the hand-curated
``easydel_essentials.json`` against the catalog, so a field renamed upstream
cannot silently leave the assistant asking about an argument that no longer
exists.

Catalog layout (deterministic, sorted keys):

* ``classes``: every config dataclass that descends from ``TrainingArguments``,
  holding only the fields it declares itself, plus ``__post_init__`` hints.
* ``trainers``: one entry per registered trainer id with its class and the
  resolved inheritance chain (``mro``). Consumers resolve the full field set by
  walking ``mro`` from the base, so base fields are stored once, not 45 times.
* ``elarge``: the eLarge YAML runner's trainer-type aliases and the defaults it
  applies on top of the dataclass defaults.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tokenize
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = REPO_ROOT / "eyvan" / "assistant_knowledge"
CATALOG_PATH = KNOWLEDGE_DIR / "easydel_trainers.json"
SCHEMA_PATH = KNOWLEDGE_DIR / "easydel_elarge_schema.json"
ESSENTIALS_PATH = KNOWLEDGE_DIR / "easydel_essentials.json"


#: Locate the sibling EasyDeL trainer sources: monorepo layout (``libs/easydel``)
#: first, then a standalone sibling checkout next to this repository.
def _default_source() -> Path:
    monorepo = REPO_ROOT.parent / "easydel" / "easydel" / "trainers"
    if monorepo.is_dir():
        return monorepo
    return REPO_ROOT.parent / "EasyDeL" / "libs" / "easydel" / "easydel" / "trainers"


DEFAULT_SOURCE = _default_source()
GENERATED_BY = "scripts/generate_easydel_catalog.py"
BASE_CLASS = "TrainingArguments"
#: Auxiliary model blocks the eLarge YAML runner understands (``<role>_model``).
LAUNCH_INPUTS = frozenset({"reference_model", "reward_model", "teacher_model", "target_model"})
#: Launch-level choices every draft needs that are not trainer arguments.
COMMON_LAUNCH_INPUTS = frozenset({"model", "dataset", "sharding"})

_ARG_SECTIONS = frozenset({"Args", "Arguments", "Attributes", "Parameters", "Fields", "Keyword Args"})
_SECTION_HEADER = re.compile(r"^[A-Z][A-Za-z ]*:$")
_DOC_ENTRY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*:\s*(.*)$")
_TOOL_COMMENT = re.compile(r"^(noqa|type:|pyright:|pragma|fmt:)")
_TYPING_PREFIX = re.compile(r"\b(?:tp|typing)\.")
_MAX_CHECK_TEXT = 200
_MAX_MESSAGE = 240

_SEQUENCE_NAMES = frozenset(
    {"list", "tuple", "set", "frozenset", "Sequence", "MutableSequence", "Iterable", "Collection", "List", "Tuple"}
)
_MAPPING_NAMES = frozenset({"dict", "Mapping", "MutableMapping", "Dict"})
_WRAPPER_NAMES = frozenset({"Annotated", "InitVar", "Required", "NotRequired", "Final"})


class CatalogError(RuntimeError):
    """The EasyDeL sources or the curated essentials cannot produce a valid catalog."""


# --------------------------------------------------------------------------- helpers


def _last_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _head_name(annotation: ast.expr) -> str | None:
    if isinstance(annotation, ast.Subscript):
        return _last_name(annotation.value)
    return _last_name(annotation)


def _jsonable(value: Any) -> Any:
    """Return ``value`` as plain JSON data or raise ``ValueError``."""

    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise ValueError("non-finite float")
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _jsonable(item) for key, item in value.items()}
    raise ValueError(f"not JSON data: {type(value).__name__}")


def _literal(node: ast.expr) -> Any:
    """Evaluate ``node`` as a JSON-able literal or raise ``ValueError``."""

    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as exc:
        raise ValueError("not a literal") from exc
    return _jsonable(value)


def _string_value(node: ast.expr | None) -> str | None:
    """Best-effort text of a string expression (implicit concat, ``+`` or f-string)."""

    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                parts.append("{" + ast.unparse(value.value) + "}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string_value(node.left), _string_value(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    collapsed = " ".join(text.split())
    return collapsed or None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _type_text(annotation: ast.expr) -> str:
    return _TYPING_PREFIX.sub("", ast.unparse(annotation))


def _summary(doc: str | None) -> str | None:
    if not doc:
        return None
    paragraph = doc.strip().split("\n\n", 1)[0]
    text = _clean(paragraph) or ""
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    sentence = match.group(1) if match else text
    return _clip(sentence, 200) or None


def _docstring_entries(doc: str | None) -> dict[str, str]:
    """Map ``name -> text`` from Google-style ``Args:``/``Attributes:`` sections."""

    entries: dict[str, list[str]] = {}
    if not doc:
        return {}
    in_section = False
    header_indent = 0
    entry_indent: int | None = None
    current: str | None = None
    for line in doc.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if not stripped:
            continue
        if _SECTION_HEADER.match(stripped) and (not in_section or indent <= header_indent):
            in_section = stripped[:-1] in _ARG_SECTIONS
            header_indent = indent
            entry_indent = None
            current = None
            continue
        if not in_section:
            continue
        if indent <= header_indent:
            in_section = False
            current = None
            continue
        match = _DOC_ENTRY.match(stripped)
        if match and (entry_indent is None or indent == entry_indent):
            entry_indent = indent
            current = match.group(1)
            entries[current] = [match.group(2)]
        elif current is not None and entry_indent is not None and indent > entry_indent:
            entries[current].append(stripped)
    return {name: text for name, parts in entries.items() if (text := _clean(" ".join(parts)))}


def _comments(source: str) -> dict[int, str]:
    found: dict[int, str] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                text = token.string.lstrip("#").strip()
                if text and not _TOOL_COMMENT.match(text):
                    found[token.start[0]] = text
    except (tokenize.TokenError, SyntaxError):
        return found
    return found


# --------------------------------------------------------------------------- modules


class _Module:
    """One parsed EasyDeL source file."""

    def __init__(self, path: Path, module: str) -> None:
        self.path = path
        self.module = module
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, filename=str(path))
        self.lines = self.source.splitlines()
        self.comments = _comments(self.source)
        self.aliases: dict[str, ast.expr] = {}
        for stmt in self.tree.body:
            target: ast.expr | None = None
            value: ast.expr | None = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, value = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                target, value = stmt.target, stmt.value
            if isinstance(target, ast.Name) and value is not None and _contains_literal(value):
                self.aliases[target.id] = value

    def field_comment(self, stmt: ast.stmt) -> str | None:
        trailing = self.comments.get(stmt.lineno)
        if trailing is not None:
            code = self.lines[stmt.lineno - 1].split("#", 1)[0].strip()
            if code:
                return trailing
        collected: list[str] = []
        line_no = stmt.lineno - 1
        while line_no >= 1 and self.lines[line_no - 1].strip().startswith("#"):
            text = self.comments.get(line_no)
            if text:
                collected.append(text)
            line_no -= 1
        return _clean(" ".join(reversed(collected)))


def _contains_literal(node: ast.expr) -> bool:
    return any(isinstance(sub, ast.Subscript) and _last_name(sub.value) == "Literal" for sub in ast.walk(node))


class _Aliases:
    """Resolve ``Literal`` type aliases: same module first, then a globally unique name."""

    def __init__(self, modules: Iterable[_Module]) -> None:
        self._by_module: dict[str, dict[str, ast.expr]] = {}
        seen: dict[str, list[ast.expr]] = {}
        for module in modules:
            self._by_module[module.module] = module.aliases
            for name, value in module.aliases.items():
                seen.setdefault(name, []).append(value)
        self._unique = {name: values[0] for name, values in seen.items() if len(values) == 1}

    def lookup(self, module: str, name: str) -> ast.expr | None:
        local = self._by_module.get(module, {})
        if name in local:
            return local[name]
        return self._unique.get(name)


class _Ann:
    """What an annotation accepts: value kinds and (optionally) closed choices."""

    def __init__(
        self,
        kinds: frozenset[str] | None,
        choices: tuple[Any, ...] = (),
        open_choices: bool = False,
        sequence: bool = False,
    ) -> None:
        self.kinds = kinds
        self.choices = choices
        self.open_choices = open_choices
        self.sequence = sequence


_ANY = _Ann(None, open_choices=True)


def _union(parts: list[_Ann]) -> _Ann:
    kinds: set[str] | None = set()
    choices: list[Any] = []
    open_choices = False
    sequence = False
    for part in parts:
        if part.kinds is None or kinds is None:
            kinds = None
        else:
            kinds |= part.kinds
        for choice in part.choices:
            if choice not in choices:
                choices.append(choice)
        open_choices = open_choices or part.open_choices
        sequence = sequence or part.sequence
    return _Ann(None if kinds is None else frozenset(kinds), tuple(choices), open_choices, sequence)


def _literal_kind(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


def _analyze(node: ast.expr, module: str, aliases: _Aliases, depth: int = 0) -> _Ann:
    if depth > 8:
        return _ANY
    if isinstance(node, ast.Constant):
        if node.value is None:
            return _Ann(frozenset({"none"}))
        if isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return _ANY
            return _analyze(parsed, module, aliases, depth + 1)
        return _ANY
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _union(
            [_analyze(node.left, module, aliases, depth + 1), _analyze(node.right, module, aliases, depth + 1)]
        )
    if isinstance(node, ast.Name | ast.Attribute):
        name = _last_name(node) or ""
        if name == "int":
            return _Ann(frozenset({"int"}))
        if name == "float":
            return _Ann(frozenset({"float", "int"}))
        if name == "bool":
            return _Ann(frozenset({"bool"}))
        if name == "str":
            return _Ann(frozenset({"str"}), open_choices=True)
        if name in _SEQUENCE_NAMES:
            return _Ann(frozenset({"list"}))
        if name in _MAPPING_NAMES:
            return _Ann(frozenset({"dict"}))
        alias = aliases.lookup(module, name) if isinstance(node, ast.Name) else None
        if alias is not None:
            return _analyze(alias, module, aliases, depth + 1)
        return _ANY
    if isinstance(node, ast.Subscript):
        head = _last_name(node.value) or ""
        args = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head == "Literal":
            values: list[Any] = []
            for arg in args:
                try:
                    values.append(_literal(arg))
                except ValueError:
                    return _ANY
            return _Ann(frozenset(_literal_kind(value) for value in values), tuple(values))
        if head == "Optional":
            return _union([_analyze(args[0], module, aliases, depth + 1), _Ann(frozenset({"none"}))])
        if head == "Union":
            return _union([_analyze(arg, module, aliases, depth + 1) for arg in args])
        if head in _WRAPPER_NAMES:
            return _analyze(args[0], module, aliases, depth + 1)
        if head in _SEQUENCE_NAMES:
            items = [arg for arg in args if not (isinstance(arg, ast.Constant) and arg.value is Ellipsis)]
            inner = _union([_analyze(arg, module, aliases, depth + 1) for arg in items]) if items else _ANY
            if inner.choices and not inner.open_choices:
                return _Ann(frozenset({"list"}), inner.choices, False, True)
            return _Ann(frozenset({"list"}))
        if head in _MAPPING_NAMES:
            return _Ann(frozenset({"dict"}))
        return _ANY
    return _ANY


# --------------------------------------------------------------------------- classes


def _registered_ids(cls: ast.ClassDef) -> list[str]:
    for decorator in cls.decorator_list:
        if not (isinstance(decorator, ast.Call) and _last_name(decorator.func) == "register"):
            continue
        if len(decorator.args) < 2:
            continue
        try:
            kind = _literal(decorator.args[0])
            ids = _literal(decorator.args[1])
        except ValueError:
            continue
        if kind != "trainer-arguments":
            continue
        if isinstance(ids, str):
            return [ids]
        if isinstance(ids, list) and all(isinstance(item, str) for item in ids):
            return list(ids)
    return []


def _is_dataclass(cls: ast.ClassDef) -> bool:
    for decorator in cls.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if _last_name(target) == "dataclass":
            return True
    return False


def _is_field_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and _last_name(node.func) == "field"


def _metadata_help(metadata: ast.expr | None) -> str | None:
    if not isinstance(metadata, ast.Dict):
        return None
    for key, value in zip(metadata.keys, metadata.values, strict=True):
        if isinstance(key, ast.Constant) and key.value == "help":
            return _clean(_string_value(value))
    return None


def _metadata_choices(metadata: ast.expr | None) -> list[Any] | None:
    if not isinstance(metadata, ast.Dict):
        return None
    for key, value in zip(metadata.keys, metadata.values, strict=True):
        if isinstance(key, ast.Constant) and key.value == "choices":
            try:
                choices = _literal(value)
            except ValueError:
                return None
            return choices if isinstance(choices, list) and choices else None
    return None


def _set_default(entry: dict[str, Any], node: ast.expr) -> None:
    try:
        entry["default"] = _literal(node)
    except ValueError:
        entry["default_expr"] = ast.unparse(node)


def _extract_fields(cls: ast.ClassDef, module: _Module, aliases: _Aliases) -> dict[str, dict[str, Any]]:
    doc_entries = _docstring_entries(ast.get_docstring(cls))
    fields: dict[str, dict[str, Any]] = {}
    for stmt in cls.body:
        if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
            continue
        name = stmt.target.id
        head = _head_name(stmt.annotation)
        if name.startswith("_") or head == "ClassVar":
            continue
        entry: dict[str, Any] = {"type": _type_text(stmt.annotation)}
        if head == "InitVar":
            entry["init_only"] = True
        help_text: str | None = None
        metadata_choices: list[Any] | None = None
        value = stmt.value
        if value is None:
            entry["required"] = True
        elif _is_field_call(value):
            assert isinstance(value, ast.Call)
            keywords = {keyword.arg: keyword.value for keyword in value.keywords if keyword.arg}
            init = keywords.get("init")
            if isinstance(init, ast.Constant) and init.value is False:
                continue
            if "default" in keywords:
                _set_default(entry, keywords["default"])
            elif "default_factory" in keywords:
                entry["default_factory"] = ast.unparse(keywords["default_factory"])
            else:
                entry["required"] = True
            help_text = _metadata_help(keywords.get("metadata"))
            metadata_choices = _metadata_choices(keywords.get("metadata"))
        else:
            _set_default(entry, value)
        entry.setdefault("required", False)
        if help_text:
            entry["help"] = help_text
            entry["help_source"] = "metadata"
        elif name in doc_entries:
            entry["help"] = doc_entries[name]
            entry["help_source"] = "docstring"
        elif comment := module.field_comment(stmt):
            entry["help"] = comment
            entry["help_source"] = "comment"
        if name in doc_entries and entry.get("help_source") == "metadata" and doc_entries[name] != help_text:
            entry["doc"] = doc_entries[name]
        analysis = _analyze(stmt.annotation, module.module, aliases)
        if analysis.kinds is not None:
            entry["accepts"] = sorted(analysis.kinds)
        if analysis.choices and not analysis.open_choices:
            entry["choices"] = list(analysis.choices)
            entry["choices_source"] = "annotation"
            if analysis.sequence:
                entry["choices_allow_list"] = True
        elif metadata_choices:
            entry["choices"] = metadata_choices
            entry["choices_source"] = "metadata"
        fields[name] = entry
    return fields


def _self_attributes(node: ast.AST) -> set[str]:
    return {
        sub.attr
        for sub in ast.walk(node)
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self"
    }


def _raise_message(body: list[ast.stmt]) -> str | None:
    for stmt in body:
        if isinstance(stmt, ast.Raise) and isinstance(stmt.exc, ast.Call) and stmt.exc.args:
            text = _clean(_string_value(stmt.exc.args[0]))
            if text:
                return _clip(text, _MAX_MESSAGE)
    return None


def _post_init_hints(cls: ast.ClassDef) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
    """Raise-guarded ``if`` tests and ``self.x not in (...)`` choices from ``__post_init__``."""

    checks: list[dict[str, Any]] = []
    choices: dict[str, list[Any]] = {}
    for stmt in cls.body:
        if not (isinstance(stmt, ast.FunctionDef) and stmt.name == "__post_init__"):
            continue
        for node in ast.walk(stmt):
            if not isinstance(node, ast.If):
                continue
            if not any(isinstance(child, ast.Raise) for child in node.body):
                continue
            checks.append(
                {
                    "if": _clip(_TYPING_PREFIX.sub("", ast.unparse(node.test)), _MAX_CHECK_TEXT),
                    "message": _raise_message(node.body),
                    "fields": sorted(_self_attributes(node.test)),
                }
            )
            for compare in ast.walk(node.test):
                if not (
                    isinstance(compare, ast.Compare)
                    and len(compare.ops) == 1
                    and isinstance(compare.ops[0], ast.NotIn)
                    and isinstance(compare.left, ast.Attribute)
                    and isinstance(compare.left.value, ast.Name)
                    and compare.left.value.id == "self"
                    and isinstance(compare.comparators[0], ast.Tuple | ast.List | ast.Set)
                ):
                    continue
                container = compare.comparators[0]
                if not isinstance(container, ast.Tuple | ast.List | ast.Set):
                    continue
                try:
                    values = [_literal(element) for element in container.elts]
                except ValueError:
                    continue
                choices.setdefault(compare.left.attr, values)
    return checks, choices


# --------------------------------------------------------------------------- eLarge


def _extract_enum_values(modules: Iterable[_Module]) -> dict[str, dict[str, Any]]:
    """Extract ``EnumClass.MEMBER -> literal`` tables from parsed modules via AST."""

    enums: dict[str, dict[str, Any]] = {}
    for module in modules:
        for stmt in module.tree.body:
            if not isinstance(stmt, ast.ClassDef):
                continue
            base_names = {_last_name(base) for base in stmt.bases}
            if not (base_names & {"Enum", "StrEnum", "IntEnum"}):
                continue
            members: dict[str, Any] = {}
            for body_stmt in stmt.body:
                target: ast.expr | None = None
                value: ast.expr | None = None
                if isinstance(body_stmt, ast.Assign) and len(body_stmt.targets) == 1:
                    target, value = body_stmt.targets[0], body_stmt.value
                elif isinstance(body_stmt, ast.AnnAssign):
                    target, value = body_stmt.target, body_stmt.value
                if isinstance(target, ast.Name) and not target.id.startswith("_") and value is not None:
                    try:
                        members[target.id] = _literal(value)
                    except ValueError:
                        continue
            if members:
                enums[stmt.name] = members
    return enums


def _extract_module_constants(modules: Iterable[_Module]) -> dict[str, dict[str, Any]]:
    """Extract top-level literal constants per module via AST."""

    constants: dict[str, dict[str, Any]] = {}
    for module in modules:
        mod_consts: dict[str, Any] = {}
        for stmt in module.tree.body:
            target: ast.expr | None = None
            value: ast.expr | None = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, value = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                target, value = stmt.target, stmt.value
            if isinstance(target, ast.Name) and not target.id.startswith("_") and value is not None:
                try:
                    mod_consts[target.id] = _literal(value)
                except ValueError:
                    continue
        if mod_consts:
            constants[module.module] = mod_consts
    return constants


def _resolve_field_default(
    entry: dict[str, Any],
    module_name: str,
    enum_values: dict[str, dict[str, Any]],
    module_constants: dict[str, dict[str, Any]],
) -> tuple[bool, Any]:
    """Resolve a dataclass field entry to a JSON-safe default value via pure AST."""

    if entry.get("init_only"):
        return False, None
    if "default" in entry:
        return True, entry["default"]
    if "default_expr" in entry:
        try:
            expr = ast.parse(entry["default_expr"], mode="eval").body
        except SyntaxError:
            return False, None
        if isinstance(expr, ast.Name):
            mod_consts = module_constants.get(module_name, {})
            if expr.id in mod_consts:
                return True, mod_consts[expr.id]
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            members = enum_values.get(expr.value.id, {})
            if expr.attr in members:
                return True, members[expr.attr]
        elif isinstance(expr, ast.Call) and _last_name(expr.func) in {"PartitionSpec", "P"}:
            try:
                return True, [_literal(arg) for arg in expr.args]
            except ValueError:
                return False, None
        return False, None
    if "default_factory" in entry:
        factory = entry["default_factory"]
        if factory == "list":
            return True, []
        if factory == "dict":
            return True, {}
        if factory.startswith("lambda"):
            try:
                expr = ast.parse(factory, mode="eval").body
            except SyntaxError:
                return False, None
            if isinstance(expr, ast.Lambda) and not expr.args.args:
                try:
                    return True, _literal(expr.body)
                except ValueError:
                    return False, None
    return False, None


def _eval_dict_expr(node: ast.expr, env: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluate a dict literal, ``dict(VAR)``, ``VAR``, or simple dict comprehension."""

    if isinstance(node, ast.Dict):
        return _eval_defaults(node, env)
    if isinstance(node, ast.Name) and isinstance(env.get(node.id), dict):
        return dict(env[node.id])
    if (
        isinstance(node, ast.Call)
        and _last_name(node.func) == "dict"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and isinstance(env.get(node.args[0].id), dict)
    ):
        return dict(env[node.args[0].id])
    if isinstance(node, ast.DictComp) and len(node.generators) == 1:
        gen = node.generators[0]
        if gen.ifs or not isinstance(gen.target, ast.Name):
            return None
        if not (isinstance(node.key, ast.Name) and node.key.id == gen.target.id):
            return None
        try:
            keys = _literal(gen.iter)
        except ValueError:
            return None
        if not isinstance(keys, list) or not all(isinstance(item, str) for item in keys):
            return None
        val_dict = _eval_dict_expr(node.value, env)
        if val_dict is not None:
            return {name: dict(val_dict) for name in keys}
        try:
            val_lit = _literal(node.value)
        except ValueError:
            return None
        return {name: val_lit for name in keys}
    return None


def _eval_defaults(node: ast.expr, env: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a defaults dict literal, following ``**VAR``, ``**TABLE["key"]``, and dict-comp spreads."""

    if not isinstance(node, ast.Dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id in env:
                try:
                    ref = _literal(value.slice)
                except ValueError:
                    continue
                spread = env[value.value.id].get(ref)
                if isinstance(spread, dict):
                    out.update(spread)
            else:
                spread = _eval_dict_expr(value, env)
                if spread is not None:
                    out.update(spread)
            continue
        try:
            name = _literal(key)
        except ValueError:
            continue
        try:
            out[name] = _literal(value)
        except ValueError:
            nested = _eval_dict_expr(value, env)
            if nested is not None:
                out[name] = nested
    return out


def _elarge_tables(
    path: Path,
    classes: dict[str, dict[str, Any]] | None = None,
    lineages: dict[str, list[str]] | None = None,
    enum_values: dict[str, dict[str, Any]] | None = None,
    module_constants: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aliases and defaults the eLarge runner applies (``infra/elarge/types/training.py``)."""

    if not path.is_file():
        return {"base_defaults": {}, "trainer_defaults": {}, "trainer_type_aliases": {}}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    aliases: dict[str, str] = {}
    base: dict[str, Any] = {}
    specific: dict[str, dict[str, Any]] = {}
    dict_env: dict[str, dict[str, Any]] = {}
    for stmt in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if isinstance(target, ast.Name) and value is not None:
            if target.id == "_TRAINER_TYPE_ALIASES":
                literal = _literal(value)
                aliases = {str(key): str(val) for key, val in literal.items()}
            elif target.id == "BASE_TRAINER_DEFAULTS":
                base = _eval_defaults(value, dict_env)
            elif target.id == "TRAINER_SPECIFIC_DEFAULTS" and isinstance(value, ast.Dict):
                specific = _eval_trainer_table(value, specific)
            elif isinstance(value, ast.Dict):
                dict_env[target.id] = _eval_defaults(value, dict_env)
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "update"
            and _last_name(stmt.value.func.value) == "TRAINER_SPECIFIC_DEFAULTS"
            and stmt.value.args
            and isinstance(stmt.value.args[0], ast.Dict)
        ):
            specific = _eval_trainer_table(stmt.value.args[0], specific)

    if not base and classes and BASE_CLASS in classes:
        enums = enum_values or {}
        consts = module_constants or {}
        base_mod = classes[BASE_CLASS]["module"]
        raw_base: dict[str, Any] = {}
        for field_name, entry in classes[BASE_CLASS]["fields"].items():
            ok, val = _resolve_field_default(entry, base_mod, enums, consts)
            if ok:
                raw_base[field_name] = val
        base_overrides = dict_env.get("_BASE_ELARGE_OVERRIDES", {})
        base = {
            **{k: v for k, v in raw_base.items() if not (k == "metrics_to_show_in_rich_pbar" and v is None)},
            **base_overrides,
        }
        if not specific and lineages:
            reg_pairs: list[tuple[str, str]] = []
            for cls_name, cls_info in classes.items():
                for raw_id in cls_info.get("registered_ids", ()):
                    reg_pairs.append((raw_id, cls_name))
            canonical_classes: dict[str, str] = {}
            for raw_id, cls_name in sorted(reg_pairs):
                normalized = raw_id.lower()
                canonical = aliases.get(normalized, normalized)
                canonical_classes.setdefault(canonical, cls_name)
            trainer_overrides = dict_env.get("_ELARGE_TRAINER_OVERRIDES", {})
            for canonical, cls_name in canonical_classes.items():
                if canonical == "base":
                    continue
                lineage = [cls for cls in lineages.get(cls_name, [cls_name]) if cls in classes]
                cls_defaults: dict[str, Any] = {}
                cls_field_names: set[str] = set()
                for anc in reversed(lineage):
                    anc_mod = classes[anc]["module"]
                    for field_name, entry in classes[anc]["fields"].items():
                        if not entry.get("init_only"):
                            cls_field_names.add(field_name)
                        ok, val = _resolve_field_default(entry, anc_mod, enums, consts)
                        if ok:
                            cls_defaults[field_name] = val
                diff = {key: val for key, val in cls_defaults.items() if key not in raw_base or raw_base[key] != val}
                overrides = trainer_overrides.get(canonical)
                if isinstance(overrides, dict):
                    diff.update({key: val for key, val in overrides.items() if key in cls_field_names})
                specific[canonical] = diff

    return {"base_defaults": base, "trainer_defaults": specific, "trainer_type_aliases": aliases}


def _eval_trainer_table(node: ast.Dict, current: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    snapshot = {"TRAINER_SPECIFIC_DEFAULTS": dict(current)}
    updated = dict(current)
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            continue
        try:
            name = _literal(key)
        except ValueError:
            continue
        if isinstance(name, str):
            updated[name] = _eval_defaults(value, snapshot)
    return updated


# --------------------------------------------------------------------------- build


def _revision(source: Path) -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    resolved = source.resolve()
    package_root = resolved.parent
    tracked = [
        str(path)
        for path in (
            resolved,
            package_root / "infra" / "elarge" / "types" / "training.py",
            package_root / "infra" / "etils.py",
        )
        if path.exists()
    ]
    if tracked:
        try:
            scoped = subprocess.run(
                [git, "-C", str(resolved), "log", "-n", "1", "--abbrev=9", "--format=%h", "--", *tracked],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if scoped.returncode == 0 and scoped.stdout.strip():
                return scoped.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        result = subprocess.run(
            [git, "-C", str(resolved), "rev-parse", "--short=9", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "unknown"


def _config_files(source: Path) -> list[Path]:
    files = [
        path
        for path in source.rglob("*.py")
        if "__pycache__" not in path.parts
        and (path.name.endswith("_config.py") or path.name in {"config.py", "training_configurations.py"})
    ]
    return sorted(files)


def _mro(name: str, bases: dict[str, list[str]], trail: tuple[str, ...] = ()) -> list[str]:
    if name in trail:
        raise CatalogError(f"inheritance cycle through {name}")
    order = [name]
    for base in bases.get(name, []):
        for ancestor in _mro(base, bases, (*trail, name)):
            if ancestor not in order:
                order.append(ancestor)
    return order


def build_catalog(source: Path) -> dict[str, Any]:
    """Statically parse the EasyDeL trainer configs under ``source`` into catalog data."""

    source = source.resolve()
    package_root = source.parent  # .../easydel
    modules = [
        _Module(path, "easydel." + ".".join(path.relative_to(package_root).with_suffix("").parts))
        for path in _config_files(source)
    ]
    if not modules:
        raise CatalogError(f"no trainer config modules under {source}")
    alias_modules = list(modules)
    etils = package_root / "infra" / "etils.py"
    if etils.is_file():
        alias_modules.append(_Module(etils, "easydel.infra.etils"))
    aliases = _Aliases(alias_modules)

    nodes: dict[str, tuple[ast.ClassDef, _Module]] = {}
    for module in modules:
        for stmt in module.tree.body:
            if isinstance(stmt, ast.ClassDef) and _is_dataclass(stmt):
                if stmt.name in nodes:
                    raise CatalogError(f"duplicate config class name {stmt.name} in {module.module}")
                nodes[stmt.name] = (stmt, module)
    bases = {name: [b for base in node.bases if (b := _last_name(base))] for name, (node, _) in nodes.items()}
    if BASE_CLASS not in nodes:
        raise CatalogError(f"{BASE_CLASS} not found under {source}")

    lineages = {name: _mro(name, bases) for name in nodes}
    config_classes = sorted(name for name, lineage in lineages.items() if BASE_CLASS in lineage)

    classes: dict[str, dict[str, Any]] = {}
    for name in config_classes:
        node, module = nodes[name]
        checks, choices = _post_init_hints(node)
        classes[name] = {
            "module": module.module,
            "bases": bases[name],
            "summary": _summary(ast.get_docstring(node)),
            "fields": _extract_fields(node, module, aliases),
            "registered_ids": _registered_ids(node),
            "_checks": checks,
            "_choices": choices,
        }

    # Fill help for redeclared fields that carry none (e.g. ``beta: float = field(default=0.05)``).
    for name in config_classes:
        lineage = [cls for cls in lineages[name] if cls in classes]
        for field_name, entry in classes[name]["fields"].items():
            if "help" in entry:
                continue
            for ancestor in lineage[1:]:
                parent = classes[ancestor]["fields"].get(field_name)
                if parent and parent.get("help"):
                    entry["help"] = parent["help"]
                    entry["help_source"] = f"inherited:{ancestor}"
                    break

    # Keep only checks and choices that reference real constructor fields of the class.
    for name in config_classes:
        lineage = [cls for cls in lineages[name] if cls in classes]
        known = {field_name for cls in lineage for field_name in classes[cls]["fields"]}
        info = classes[name]
        checks = []
        for check in info.pop("_checks"):
            referenced = [field_name for field_name in check["fields"] if field_name in known]
            if referenced:
                checks.append({**check, "fields": referenced})
        if checks:
            info["checks"] = checks
        choices = {key: value for key, value in info.pop("_choices").items() if key in known}
        if choices:
            info["validated_choices"] = choices

    enum_values = _extract_enum_values(alias_modules)
    module_constants = _extract_module_constants(alias_modules)
    elarge = _elarge_tables(
        package_root / "infra" / "elarge" / "types" / "training.py",
        classes=classes,
        lineages=lineages,
        enum_values=enum_values,
        module_constants=module_constants,
    )
    type_aliases: dict[str, str] = elarge["trainer_type_aliases"]

    trainers: dict[str, dict[str, Any]] = {}
    for name in config_classes:
        ids = classes[name]["registered_ids"]
        if not ids:
            continue
        primary = ids[0]
        if primary in trainers:
            raise CatalogError(f"trainer id {primary!r} registered by {trainers[primary]['class']} and {name}")
        normalized = primary.lower()
        trainers[primary] = {
            "class": name,
            "module": classes[name]["module"],
            "aliases": ids[1:],
            "elarge_trainer_type": type_aliases.get(normalized, normalized),
            "summary": classes[name]["summary"],
            "mro": [cls for cls in lineages[name] if cls in classes],
        }

    return {
        "easydel_revision": _revision(source),
        "generated_by": GENERATED_BY,
        "source": "/".join(source.relative_to(package_root.parent).parts),
        "elarge": elarge,
        "classes": classes,
        "trainers": trainers,
    }


# --------------------------------------------------------------------------- eLarge schema


def _safe_const_eval(node: ast.expr) -> Any:
    """Evaluate JSON literals plus simple integer bit-shifts like ``1 << 16``."""

    try:
        return _literal(node)
    except ValueError:
        pass
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left = _safe_const_eval(node.left)
        right = _safe_const_eval(node.right)
        if (
            isinstance(left, int)
            and isinstance(right, int)
            and not isinstance(left, bool)
            and not isinstance(right, bool)
        ):
            return left << right
    raise ValueError("not a constant expression")


def _strenum_literal_node(cls: ast.ClassDef) -> ast.expr | None:
    """Turn a ``StrEnum`` class definition into a synthetic ``Literal[...]`` AST node."""

    is_enum = any(_last_name(base) in {"StrEnum", "Enum"} for base in cls.bases)
    if not is_enum:
        return None
    values: list[ast.expr] = []
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name.startswith("_"):
                continue
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                values.append(ast.Constant(value=stmt.value.value))
    if not values:
        return None
    slice_node: ast.expr = ast.Tuple(elts=values, ctx=ast.Load()) if len(values) > 1 else values[0]
    return ast.Subscript(value=ast.Name(id="Literal", ctx=ast.Load()), slice=slice_node, ctx=ast.Load())


def _extract_strenum_values(module: _Module) -> dict[str, list[str]]:
    """Extract ``ClassName -> [str_value, ...]`` for every ``StrEnum`` in ``module``."""

    enums: dict[str, list[str]] = {}
    for stmt in module.tree.body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        if not any(_last_name(base) in {"StrEnum", "Enum"} for base in stmt.bases):
            continue
        values: list[str] = []
        for body_stmt in stmt.body:
            if (
                isinstance(body_stmt, ast.Assign)
                and len(body_stmt.targets) == 1
                and isinstance(body_stmt.targets[0], ast.Name)
                and not body_stmt.targets[0].id.startswith("_")
                and isinstance(body_stmt.value, ast.Constant)
                and isinstance(body_stmt.value.value, str)
            ):
                values.append(body_stmt.value.value)
        if values:
            enums[stmt.name] = values
    return enums


def _schema_aliases(modules: Iterable[_Module]) -> _Aliases:
    """Build an ``_Aliases`` table that also resolves ``StrEnum`` classes to their string literals."""

    enriched: list[_Module] = []
    for mod in modules:
        for stmt in mod.tree.body:
            if isinstance(stmt, ast.ClassDef):
                lit_node = _strenum_literal_node(stmt)
                if lit_node is not None and stmt.name not in mod.aliases:
                    mod.aliases[stmt.name] = lit_node
        enriched.append(mod)
    return _Aliases(enriched)


def _typed_config_defaults(cls: ast.ClassDef) -> dict[str, tuple[str, Any]]:
    """Extract ``field -> ("default" | "default_expr", value)`` from ``@typed_config(defaults={...})``."""

    defaults: dict[str, tuple[str, Any]] = {}
    for decorator in cls.decorator_list:
        if not (isinstance(decorator, ast.Call) and _last_name(decorator.func) == "typed_config"):
            continue
        for kw in decorator.keywords:
            if kw.arg != "defaults" or not isinstance(kw.value, ast.Dict):
                continue
            for key, value in zip(kw.value.keys, kw.value.values, strict=True):
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                    continue
                try:
                    defaults[key.value] = ("default", _safe_const_eval(value))
                except ValueError:
                    defaults[key.value] = ("default_expr", ast.unparse(value))
    return defaults


def _unwrap_required_annotation(annotation: ast.expr, *, default_required: bool) -> tuple[ast.expr, bool]:
    """Strip outer ``Required[T]`` / ``NotRequired[T]`` wrappers and report requiredness."""

    if isinstance(annotation, ast.Subscript):
        head = _last_name(annotation.value)
        if head == "Required":
            return annotation.slice, True
        if head == "NotRequired":
            return annotation.slice, False
    return annotation, default_required


def _extract_typed_dict_fields(
    cls: ast.ClassDef,
    module: _Module,
    aliases: _Aliases,
    *,
    inherited: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract fields, types, choices, defaults, and docs from a ``TypedDict`` or dataclass."""

    default_required = True
    for kw in cls.keywords:
        if kw.arg == "total" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
            default_required = False
    is_dc = _is_dataclass(cls)
    tc_defaults = _typed_config_defaults(cls)
    doc_entries = _docstring_entries(ast.get_docstring(cls))
    fields: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (inherited or {}).items()}

    for stmt in cls.body:
        if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
            continue
        name = stmt.target.id
        head = _head_name(stmt.annotation)
        if name.startswith("_") or head == "ClassVar":
            continue
        inner_ann, is_required = _unwrap_required_annotation(stmt.annotation, default_required=default_required)
        if is_dc and stmt.value is not None:
            is_required = False
        entry: dict[str, Any] = {
            "type": _type_text(inner_ann),
            "required": is_required,
        }
        if name in tc_defaults:
            kind, val = tc_defaults[name]
            entry[kind] = val
        elif stmt.value is not None:
            if _is_field_call(stmt.value):
                assert isinstance(stmt.value, ast.Call)
                keywords = {kw.arg: kw.value for kw in stmt.value.keywords if kw.arg}
                if "default" in keywords:
                    _set_default(entry, keywords["default"])
                elif "default_factory" in keywords:
                    entry["default_factory"] = ast.unparse(keywords["default_factory"])
            else:
                _set_default(entry, stmt.value)
        if name in doc_entries:
            entry["help"] = doc_entries[name]
        elif comment := module.field_comment(stmt):
            entry["help"] = comment
        analysis = _analyze(inner_ann, module.module, aliases)
        if analysis.kinds is not None:
            entry["accepts"] = sorted(analysis.kinds)
        if analysis.choices and not analysis.open_choices:
            entry["choices"] = list(analysis.choices)
            if analysis.sequence:
                entry["choices_allow_list"] = True
        elif analysis.choices:
            # Open string unions that also document canonical Literal values (e.g. DTypeLike, ModelCfg.task)
            entry["suggested_choices"] = list(analysis.choices)
        fields[name] = entry
    return fields


def _find_class(module: _Module, name: str) -> ast.ClassDef:
    for stmt in module.tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == name:
            return stmt
    raise CatalogError(f"class {name!r} not found in {module.path}")


def _extract_elarge_only_keys(training_path: Path) -> tuple[list[str], list[str]]:
    """Extract ``ELARGE_ONLY_TRAINER_KEYS`` and ``ELARGE_ENVIRONMENT_TRAINER_KEYS`` via AST."""

    if not training_path.is_file():
        return [], []
    tree = ast.parse(training_path.read_text(encoding="utf-8"), filename=str(training_path))
    only_keys: list[str] = []
    env_keys: list[str] = []
    for stmt in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not (isinstance(target, ast.Name) and value is not None):
            continue
        if target.id == "ELARGE_ONLY_TRAINER_KEYS":
            try:
                vals = _literal(value)
                if isinstance(vals, list):
                    only_keys = [str(v) for v in vals]
            except ValueError:
                pass
        elif target.id == "ELARGE_ENVIRONMENT_TRAINER_KEYS":
            node = value.args[0] if isinstance(value, ast.Call) and value.args else value
            if isinstance(node, ast.Set | ast.Tuple | ast.List):
                extracted: list[str] = []
                for elt in node.elts:
                    try:
                        extracted.append(str(_literal(elt)))
                    except ValueError:
                        continue
                env_keys = sorted(extracted)
    return only_keys, env_keys


def _extract_dict_param_accesses(nodes: Iterable[ast.AST], dict_var: str) -> dict[str, dict[str, Any]]:
    """Extract ``params.get("k", default)``, ``params["k"]``, and ``"k" in params`` accesses via AST."""

    found: dict[str, dict[str, Any]] = {}
    for root in nodes:
        for node in ast.walk(root):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == dict_var
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                key = node.args[0].value
                entry = found.setdefault(key, {"required": False})
                if len(node.args) >= 2 and "default" not in entry:
                    try:
                        entry["default"] = _literal(node.args[1])
                    except ValueError:
                        pass
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == dict_var
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                key = node.slice.value
                entry = found.setdefault(key, {"required": False})
                if "default" not in entry:
                    entry["required"] = True
            elif (
                isinstance(node, ast.Compare)
                and len(node.ops) == 1
                and isinstance(node.ops[0], ast.In | ast.NotIn)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
                and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id == dict_var
            ):
                found.setdefault(node.left.value, {"required": False})
    return found


def _extract_schema_keys(node: ast.expr, str_consts: dict[str, str]) -> list[str]:
    """Extract parameter keys from a flat validation schema dict (supporting ``dict.fromkeys(S.split(), ...)``)."""

    if not isinstance(node, ast.Dict):
        return []
    keys: list[str] = []
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "fromkeys"
                and _last_name(value.func.value) == "dict"
                and value.args
            ):
                seq = value.args[0]
                if (
                    isinstance(seq, ast.Call)
                    and isinstance(seq.func, ast.Attribute)
                    and seq.func.attr == "split"
                    and not seq.args
                ):
                    src = seq.func.value
                    text: str | None = None
                    if isinstance(src, ast.Name):
                        text = str_consts.get(src.id)
                    elif isinstance(src, ast.Constant) and isinstance(src.value, str):
                        text = src.value
                    if text:
                        for token in text.split():
                            if token not in keys:
                                keys.append(token)
            continue
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value not in keys:
            keys.append(key.value)
    return keys


def _parse_action_aliases(node: ast.expr | None) -> dict[str, list[str]]:
    """Parse ``_ACTION_ALIASES`` (dict literal or ``dict(p.split(':') for p in '...'.split())``)."""

    by_canonical: dict[str, list[str]] = {}
    if node is None:
        return by_canonical
    pairs: list[tuple[str, str]] = []
    if isinstance(node, ast.Dict):
        try:
            raw = _literal(node)
        except ValueError:
            raw = {}
        if isinstance(raw, dict):
            pairs = [(str(k), str(v)) for k, v in raw.items()]
    elif (
        isinstance(node, ast.Call)
        and _last_name(node.func) == "dict"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.GeneratorExp)
        and len(node.args[0].generators) == 1
    ):
        iter_node = node.args[0].generators[0].iter
        if (
            isinstance(iter_node, ast.Call)
            and isinstance(iter_node.func, ast.Attribute)
            and iter_node.func.attr == "split"
            and isinstance(iter_node.func.value, ast.Constant)
            and isinstance(iter_node.func.value.value, str)
        ):
            for token in iter_node.func.value.value.split():
                if ":" in token:
                    alias, canonical = token.split(":", 1)
                    pairs.append((alias, canonical))
    for alias, canonical in pairs:
        by_canonical.setdefault(canonical, []).append(alias)
    return {canonical: sorted(set(aliases)) for canonical, aliases in by_canonical.items()}


def _collect_deprecated_params(
    root_nodes: Iterable[ast.AST],
    params: dict[str, Any],
    funcs: dict[str, ast.FunctionDef],
) -> list[str]:
    """Find parameter names referenced in deprecation messages within ``root_nodes`` and local helpers."""

    deprecated: list[str] = []
    queue: list[ast.AST] = list(root_nodes)
    visited_funcs: set[str] = set()
    while queue:
        root = queue.pop(0)
        for sub in ast.walk(root):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "deprecated" in sub.value.lower():
                for param_name in params:
                    if param_name in sub.value and param_name not in deprecated:
                        deprecated.append(param_name)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                callee = sub.func.id
                if callee in funcs and callee not in visited_funcs:
                    visited_funcs.add(callee)
                    queue.extend(funcs[callee].body)
    return sorted(deprecated)


def _extract_validated_schema_params(nodes: Iterable[ast.AST], schemas: dict[str, list[str]]) -> list[str]:
    """Collect keys referenced via ``_validate_params(params, _SCHEMA, ...)`` calls."""

    keys: list[str] = []
    for root in nodes:
        for node in ast.walk(root):
            if (
                isinstance(node, ast.Call)
                and _last_name(node.func) == "_validate_params"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "params"
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id in schemas
            ):
                for key in schemas[node.args[1].id]:
                    if key not in keys:
                        keys.append(key)
    return keys


def _merge_param_accesses(target: dict[str, dict[str, Any]], extra: dict[str, dict[str, Any]]) -> None:
    """Merge extracted dict-param entries into ``target`` without losing defaults or required flags."""

    for key, info in extra.items():
        if key not in target:
            target[key] = dict(info)
            continue
        if "default" in info and "default" not in target[key]:
            target[key]["default"] = info["default"]
        if info.get("required") and "default" not in target[key]:
            target[key]["required"] = True


def _extract_elarge_actions(elarge_script_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract supported actions, action params, and ``serve`` / ``serve.replicas`` schema from ``elarge.py``."""

    if not elarge_script_path.is_file():
        return {}, {}
    tree = ast.parse(elarge_script_path.read_text(encoding="utf-8"), filename=str(elarge_script_path))
    actions: dict[str, Any] = {}
    serve_fields: dict[str, dict[str, Any]] = {}
    serve_deprecated: list[str] = []
    replicas_fields: dict[str, dict[str, Any]] = {}

    funcs: dict[str, ast.FunctionDef] = {}
    str_consts: dict[str, str] = {}
    schemas: dict[str, list[str]] = {}
    action_handlers_node: ast.Dict | None = None
    action_aliases_node: ast.expr | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            funcs[stmt.name] = stmt
            continue
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not (isinstance(target, ast.Name) and value is not None):
            continue
        if target.id == "_ACTION_HANDLERS" and isinstance(value, ast.Dict):
            action_handlers_node = value
        elif target.id == "_ACTION_ALIASES":
            action_aliases_node = value
        elif isinstance(value, ast.Constant) and isinstance(value.value, str):
            str_consts[target.id] = value.value
        elif isinstance(value, ast.Dict) and target.id.endswith("_SCHEMA"):
            schemas[target.id] = _extract_schema_keys(value, str_consts)

    serve_replicated = funcs.get("_serve_replicated")
    if serve_replicated is not None:
        replicas_fields = _extract_dict_param_accesses(serve_replicated.body, "replicas_params")
        for node in ast.walk(serve_replicated):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            callee = funcs.get(node.func.id)
            if callee is None:
                continue
            param_names = [arg.arg for arg in (*callee.args.posonlyargs, *callee.args.args)]
            matched_var: str | None = None
            for idx, arg_node in enumerate(node.args):
                if isinstance(arg_node, ast.Name) and arg_node.id == "replicas_params" and idx < len(param_names):
                    matched_var = param_names[idx]
                    break
            if matched_var is None:
                for kw in node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id == "replicas_params":
                        matched_var = kw.arg
                        break
            if matched_var is not None:
                _merge_param_accesses(replicas_fields, _extract_dict_param_accesses(callee.body, matched_var))

    if action_handlers_node is not None:
        aliases_by_canonical = _parse_action_aliases(action_aliases_node)
        for key, handler_expr in zip(action_handlers_node.keys, action_handlers_node.values, strict=True):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                continue
            canonical = key.value
            aliases = aliases_by_canonical.get(canonical, [])
            params: dict[str, dict[str, Any]] = {}
            deprecated: list[str] = []
            if isinstance(handler_expr, ast.Name) and handler_expr.id in funcs:
                handler_fn = funcs[handler_expr.id]
                params = _extract_dict_param_accesses(handler_fn.body, "params")
                for schema_key in _extract_validated_schema_params(handler_fn.body, schemas):
                    params.setdefault(schema_key, {"required": False})
                deprecated = _collect_deprecated_params(handler_fn.body, params, funcs)
            if canonical in {"to_json", "to_yaml"}:
                params.setdefault("path", {"required": True, "type": "str"})
            if canonical == "serve":
                serve_fields = {k: dict(v) for k, v in params.items()}
                serve_deprecated = deprecated
            entry: dict[str, Any] = {
                "aliases": aliases,
                "params": params,
            }
            if deprecated:
                entry["deprecated_params"] = deprecated
            actions[canonical] = entry
    elif "_run_action" in funcs:
        for body_stmt in funcs["_run_action"].body:
            if not isinstance(body_stmt, ast.If):
                continue
            test = body_stmt.test
            if not (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.left, ast.Name)
                and test.left.id == "action"
            ):
                continue
            names: list[str] = []
            if isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0], ast.Constant):
                if isinstance(test.comparators[0].value, str):
                    names = [test.comparators[0].value]
            elif isinstance(test.ops[0], ast.In) and isinstance(test.comparators[0], ast.Set | ast.Tuple | ast.List):
                for elt in test.comparators[0].elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        names.append(elt.value)
            if not names:
                continue
            canonical = names[0]
            aliases = sorted(n for n in names[1:])
            params = _extract_dict_param_accesses(body_stmt.body, "params")
            if canonical in {"to_json", "to_yaml"}:
                params.setdefault("path", {"required": True, "type": "str"})
            deprecated = _collect_deprecated_params([body_stmt], params, funcs)
            if canonical == "serve":
                serve_fields = {k: dict(v) for k, v in params.items()}
                serve_deprecated = deprecated
            entry = {
                "aliases": aliases,
                "params": params,
            }
            if deprecated:
                entry["deprecated_params"] = deprecated
            actions[canonical] = entry

    serve_section: dict[str, Any] = {
        "summary": "eSurge OpenAI-compatible HTTP serving action parameters from easydel.scripts.elarge.",
        "fields": serve_fields,
        "replicas_fields": replicas_fields,
        "deprecated_fields": serve_deprecated,
    }
    return actions, serve_section


def _decorator_registered_names(cls: ast.ClassDef, target_names: set[str]) -> list[str]:
    """Collect all string names registered by matching class decorators (supports stacked decorators)."""

    names: list[str] = []
    for decorator in cls.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        func_name = _last_name(decorator.func)
        if func_name not in target_names:
            continue
        arg_node: ast.expr | None = decorator.args[0] if decorator.args else None
        if arg_node is None:
            for kw in decorator.keywords:
                if kw.arg == "name":
                    arg_node = kw.value
                    break
        if arg_node is None:
            continue
        try:
            raw = _literal(arg_node)
        except ValueError:
            continue
        if isinstance(raw, str):
            if raw not in names:
                names.append(raw)
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item not in names:
                    names.append(item)
    return names


def _extract_init_params(cls: ast.ClassDef) -> list[str]:
    """Extract public ``__init__`` parameter names of ``cls`` (excluding ``self``)."""

    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            params = [
                arg.arg
                for arg in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)
                if arg.arg != "self" and not arg.arg.startswith("_")
            ]
            return params
    return []


def _extract_environments(env_dir: Path, package_root: Path) -> dict[str, Any]:
    """Extract registered RL environments and CLI harness presets from ``easydel/environments``."""

    registered: list[dict[str, Any]] = []
    harnesses: list[dict[str, Any]] = []
    if not env_dir.is_dir():
        return {"registered": registered, "harnesses": harnesses}

    for path in sorted(env_dir.glob("*.py")):
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        mod_name = "easydel." + ".".join(path.relative_to(package_root).with_suffix("").parts)
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                names = _decorator_registered_names(stmt, {"register_environment"})
                if names:
                    registered.append(
                        {
                            "id": names[0],
                            "aliases": names[1:],
                            "class": stmt.name,
                            "module": mod_name,
                            "summary": _summary(ast.get_docstring(stmt)) or "",
                            "init_params": _extract_init_params(stmt),
                        }
                    )
            if path.name == "harnesses.py":
                target: ast.expr | None = None
                value: ast.expr | None = None
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target, value = stmt.targets[0], stmt.value
                elif isinstance(stmt, ast.AnnAssign):
                    target, value = stmt.target, stmt.value
                if isinstance(target, ast.Name) and target.id == "_HARNESS_PRESETS" and isinstance(value, ast.Dict):
                    for key, val in zip(value.keys, value.values, strict=True):
                        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                            continue
                        protocol = "openai_chat"
                        requires_git = False
                        if isinstance(val, ast.Call):
                            for kw in val.keywords:
                                if kw.arg == "protocol" and isinstance(kw.value, ast.Constant):
                                    protocol = str(kw.value.value)
                                elif kw.arg == "requires_git" and isinstance(kw.value, ast.Constant):
                                    requires_git = bool(kw.value.value)
                        harnesses.append(
                            {
                                "id": key.value,
                                "protocol": protocol,
                                "requires_git": requires_git,
                            }
                        )

    registered.sort(key=lambda item: item["id"])
    harnesses.sort(key=lambda item: item["id"])
    return {"registered": registered, "harnesses": harnesses}


def _extract_spec_parsers(specs_path: Path) -> dict[str, dict[str, Any]]:
    """Extract spec-registered parsers from ``_specs.py`` (``_spec(...)`` / ``ThinkingParserSpec(...)``)."""

    specs: dict[str, dict[str, Any]] = {}
    if not specs_path.is_file():
        return specs
    tree = ast.parse(specs_path.read_text(encoding="utf-8"), filename=str(specs_path))
    for stmt in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not (isinstance(target, ast.Name) and isinstance(value, ast.Call)):
            continue
        call: ast.Call | None = None
        func_name = _last_name(value.func)
        if func_name == "_spec":
            call = value
        elif (
            func_name == "build_thinking_parser"
            and value.args
            and isinstance(value.args[0], ast.Call)
            and _last_name(value.args[0].func) == "ThinkingParserSpec"
        ):
            call = value.args[0]
        if call is None:
            continue
        kws = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        cls_node = call.args[0] if len(call.args) >= 1 else kws.get("class_name")
        names_node = call.args[1] if len(call.args) >= 2 else kws.get("names")
        doc_node = call.args[2] if len(call.args) >= 3 else kws.get("doc")
        mod_node = kws.get("module_name") or kws.get("module")
        if cls_node is None or names_node is None:
            continue
        try:
            cls_name = _literal(cls_node)
            raw_names = _literal(names_node)
        except ValueError:
            continue
        if not isinstance(cls_name, str):
            continue
        if isinstance(raw_names, str):
            names = [raw_names]
        elif isinstance(raw_names, list) and raw_names and all(isinstance(item, str) for item in raw_names):
            names = list(raw_names)
        else:
            continue
        explicit_mod: str | None = None
        if mod_node is not None:
            try:
                raw_mod = _literal(mod_node)
            except ValueError:
                raw_mod = None
            if isinstance(raw_mod, str):
                explicit_mod = raw_mod
        specs[target.id] = {
            "id": names[0],
            "aliases": names[1:],
            "class": cls_name,
            "summary": _summary(_string_value(doc_node)) or "",
            "_explicit_module": explicit_mod,
        }
    return specs


def _extract_registered_parsers(parsers_dir: Path, package_root: Path) -> list[dict[str, Any]]:
    """Extract registered tool or reasoning parsers from ``@register_module`` classes and ``_specs.py`` factories."""

    parsers: list[dict[str, Any]] = []
    if not parsers_dir.is_dir():
        return parsers
    specs_path = parsers_dir / "_specs.py"
    spec_defs = _extract_spec_parsers(specs_path)
    emitted_specs: set[str] = set()

    for path in sorted(parsers_dir.glob("*.py")):
        if path.name.startswith("_") or path.name.startswith("abstract_") or path.name == "utils.py":
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        mod_name = "easydel." + ".".join(path.relative_to(package_root).with_suffix("").parts)
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                names = _decorator_registered_names(stmt, {"register_module"})
                if not names:
                    continue
                parsers.append(
                    {
                        "id": names[0],
                        "aliases": names[1:],
                        "class": stmt.name,
                        "module": mod_name,
                        "summary": _summary(ast.get_docstring(stmt)) or "",
                    }
                )
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 1 and stmt.module == "_specs":
                for alias in stmt.names:
                    spec = spec_defs.get(alias.name)
                    if spec is None or alias.name in emitted_specs:
                        continue
                    parsers.append(
                        {
                            "id": spec["id"],
                            "aliases": list(spec["aliases"]),
                            "class": spec["class"],
                            "module": mod_name,
                            "summary": spec["summary"],
                        }
                    )
                    emitted_specs.add(alias.name)

    if spec_defs:
        specs_mod = "easydel." + ".".join(specs_path.relative_to(package_root).with_suffix("").parts)
        for var_name, spec in spec_defs.items():
            if var_name in emitted_specs:
                continue
            parsers.append(
                {
                    "id": spec["id"],
                    "aliases": list(spec["aliases"]),
                    "class": spec["class"],
                    "module": spec["_explicit_module"] or specs_mod,
                    "summary": spec["summary"],
                }
            )

    parsers.sort(key=lambda item: item["id"])
    return parsers


_BENCHMARK_CATEGORY_ORDER: tuple[str, ...] = ("math", "science", "coding", "agentic", "lm_eval")


def _extract_benchmarks(
    registry_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Statically extract ``BENCHMARK_SPECS`` from ``benchmark_registry.py`` via pure AST."""

    if not registry_path.is_file():
        return [], {cat: [] for cat in _BENCHMARK_CATEGORY_ORDER}
    source = registry_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(registry_path))

    field_names: list[str] = []
    field_defaults: dict[str, Any] = {}
    specs_node: ast.expr | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "BenchmarkSpec":
            for body_stmt in stmt.body:
                if not (isinstance(body_stmt, ast.AnnAssign) and isinstance(body_stmt.target, ast.Name)):
                    continue
                fname = body_stmt.target.id
                if fname.startswith("_"):
                    continue
                field_names.append(fname)
                if body_stmt.value is not None:
                    try:
                        field_defaults[fname] = _literal(body_stmt.value)
                    except ValueError:
                        pass
        else:
            target: ast.expr | None = None
            value: ast.expr | None = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, value = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                target, value = stmt.target, stmt.value
            if isinstance(target, ast.Name) and target.id == "BENCHMARK_SPECS" and value is not None:
                specs_node = value

    if specs_node is None or not isinstance(specs_node, ast.Tuple | ast.List):
        raise CatalogError(f"BENCHMARK_SPECS literal tuple/list not found in {registry_path}")

    benchmarks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for elt in specs_node.elts:
        if not (isinstance(elt, ast.Call) and _last_name(elt.func) == "BenchmarkSpec"):
            continue
        entry: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in field_defaults.items()}
        for idx, arg in enumerate(elt.args):
            if idx < len(field_names):
                try:
                    entry[field_names[idx]] = _literal(arg)
                except ValueError as exc:
                    raise CatalogError(
                        f"non-literal positional arg {field_names[idx]} in BenchmarkSpec ({registry_path})"
                    ) from exc
        for kw in elt.keywords:
            if not kw.arg:
                continue
            try:
                entry[kw.arg] = _literal(kw.value)
            except ValueError as exc:
                raise CatalogError(f"non-literal kwarg {kw.arg!r} in BenchmarkSpec ({registry_path})") from exc
        bench_id = entry.get("id")
        if not isinstance(bench_id, str) or not bench_id.strip():
            raise CatalogError(f"BenchmarkSpec missing string id in {registry_path}")
        if bench_id in seen_ids:
            raise CatalogError(f"duplicate BenchmarkSpec id {bench_id!r} in {registry_path}")
        seen_ids.add(bench_id)
        if not isinstance(entry.get("aliases"), list):
            entry["aliases"] = list(entry.get("aliases") or ())
        benchmarks.append(entry)

    by_category: dict[str, list[dict[str, Any]]] = {cat: [] for cat in _BENCHMARK_CATEGORY_ORDER}
    for item in benchmarks:
        cat = str(item.get("category") or "lm_eval")
        by_category.setdefault(cat, []).append(item)
    return benchmarks, by_category


def _schema_revision(package_root: Path) -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    resolved = package_root.resolve()
    tracked = [
        str(path)
        for path in (
            resolved / "infra" / "elarge" / "types",
            resolved / "infra" / "base_config.py",
            resolved / "infra" / "etils.py",
            resolved / "infra" / "factory.py",
            resolved / "inference" / "esurge" / "config.py",
            resolved / "inference" / "evaluations" / "benchmark_registry.py",
            resolved / "scripts" / "elarge.py",
            resolved / "environments",
            resolved / "inference" / "tools" / "parsers",
            resolved / "inference" / "reasoning" / "parsers",
        )
        if path.exists()
    ]
    if tracked:
        try:
            scoped = subprocess.run(
                [git, "-C", str(resolved), "log", "-n", "1", "--abbrev=9", "--format=%h", "--", *tracked],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if scoped.returncode == 0 and scoped.stdout.strip():
                return scoped.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return _revision(resolved / "trainers")


def build_elarge_schema(package_root: Path) -> dict[str, Any]:
    """Statically parse eLarge types, actions, eSurge configs, environments, and parsers via AST."""

    package_root = package_root.resolve()
    types_dir = package_root / "infra" / "elarge" / "types"
    required_type_files = ("aliases", "root", "model", "infra", "data", "engine", "eval", "quantization")
    type_modules: dict[str, _Module] = {}
    for stem in required_type_files:
        path = types_dir / f"{stem}.py"
        if not path.is_file():
            raise CatalogError(f"missing eLarge types module {path}")
        type_modules[stem] = _Module(path, f"easydel.infra.elarge.types.{stem}")

    extra_modules: dict[str, _Module] = {}
    for key, rel in (
        ("etils", ("infra", "etils.py")),
        ("factory", ("infra", "factory.py")),
        ("base_config", ("infra", "base_config.py")),
        ("esurge_config", ("inference", "esurge", "config.py")),
    ):
        path = package_root.joinpath(*rel)
        if path.is_file():
            mod_id = "easydel." + ".".join(path.relative_to(package_root).with_suffix("").parts)
            extra_modules[key] = _Module(path, mod_id)

    aliases = _schema_aliases([*type_modules.values(), *extra_modules.values()])

    # Extract enums and literal aliases for UI pickers & validation.
    etils_enums = _extract_strenum_values(extra_modules["etils"]) if "etils" in extra_modules else {}
    factory_enums = _extract_strenum_values(extra_modules["factory"]) if "factory" in extra_modules else {}

    def _alias_choices(mod: _Module, alias_name: str) -> list[Any]:
        node = mod.aliases.get(alias_name)
        if node is None:
            return []
        return list(_analyze(node, mod.module, aliases).choices)

    enums: dict[str, list[Any]] = {
        "attention_mechanisms": _alias_choices(extra_modules["etils"], "AVAILABLE_ATTENTION_MECHANISMS")
        if "etils" in extra_modules
        else [],
        "backends": etils_enums.get("EasyDeLBackends", []),
        "dataset_types": _alias_choices(type_modules["aliases"], "DatasetTypeLike"),
        "dtypes": _alias_choices(type_modules["aliases"], "DTypeLike"),
        "gradient_checkpointers": etils_enums.get("EasyDeLGradientCheckPointers", []),
        "moe_methods": _alias_choices(extra_modules["etils"], "AVAILABLE_MOE_METHODS")
        if "etils" in extra_modules
        else [],
        "operation_impls": _alias_choices(type_modules["aliases"], "OperationImplName"),
        "optimizers": etils_enums.get("EasyDeLOptimizers", []),
        "platforms": etils_enums.get("EasyDeLPlatforms", []),
        "precisions": _alias_choices(type_modules["aliases"], "PrecisionLike"),
        "schedulers": etils_enums.get("EasyDeLSchedulers", []),
        "tasks": factory_enums.get("TaskType", []),
    }

    # Root eLMConfig + sections
    root_cls = _find_class(type_modules["root"], "eLMConfig")
    root_fields = _extract_typed_dict_fields(root_cls, type_modules["root"], aliases)
    # eLargeModel.build_reward_model() consumes top-level `reward_model` alongside `reward_*` overrides.
    if "reward_model" not in root_fields:
        root_fields["reward_model"] = {
            "type": "ModelCfg",
            "required": False,
            "help": "Reward model configuration for RL/preference trainers (GRPO, PPO, Online DPO, etc.).",
        }

    model_cls = _find_class(type_modules["model"], "ModelCfg")
    loader_cls = _find_class(type_modules["model"], "LoaderCfg")
    op_configs_cls = _find_class(type_modules["model"], "OperationConfigsDict")
    sharding_cls = _find_class(type_modules["infra"], "ShardingCfg")
    platform_cls = _find_class(type_modules["infra"], "PlatformCfg")

    quant_model_cls = _find_class(type_modules["quantization"], "EasyDeLQuantizationCfg")
    quant_train_cls = _find_class(type_modules["quantization"], "QuantizedTrainingCfg")
    quant_cls = _find_class(type_modules["quantization"], "QuantizationCfg")
    quant_train_fields = _extract_typed_dict_fields(quant_train_cls, type_modules["quantization"], aliases)
    quant_fields = _extract_typed_dict_fields(
        quant_cls, type_modules["quantization"], aliases, inherited=quant_train_fields
    )

    text_inform_cls = _find_class(type_modules["data"], "TextDatasetInformCfg")
    visual_inform_cls = _find_class(type_modules["data"], "VisualDatasetInformCfg")
    tokenization_cls = _find_class(type_modules["data"], "TokenizationCfg")
    save_cls = _find_class(type_modules["data"], "DatasetSaveCfg")
    base_mixture_cls = _find_class(type_modules["data"], "DatasetMixtureCfg")
    data_mixture_cls = _find_class(type_modules["data"], "DataMixtureCfg")
    base_mixture_fields = _extract_typed_dict_fields(base_mixture_cls, type_modules["data"], aliases)
    mixture_fields = _extract_typed_dict_fields(
        data_mixture_cls, type_modules["data"], aliases, inherited=base_mixture_fields
    )

    base_cfg_cls = _find_class(type_modules["engine"], "BaseCfg")
    esurge_cfg_cls = _find_class(type_modules["engine"], "eSurgeCfg")
    eval_cls = _find_class(type_modules["eval"], "EvalKwargs")
    bench_cls = _find_class(type_modules["eval"], "BenchmarkConfig")
    eval_fields = _extract_typed_dict_fields(eval_cls, type_modules["eval"], aliases)
    bench_fields = _extract_typed_dict_fields(bench_cls, type_modules["eval"], aliases, inherited=eval_fields)

    base_config_values_fields: dict[str, dict[str, Any]] = {}
    if "base_config" in extra_modules:
        bc_cls = _find_class(extra_modules["base_config"], "EasyDeLBaseConfigDict")
        base_config_values_fields = _extract_typed_dict_fields(bc_cls, extra_modules["base_config"], aliases)

    esurge_subsection_map = {
        "runtime": "eSurgeRuntimeConfig",
        "cache": "eSurgeCacheRuntimeConfig",
        "context": "eSurgeContextConfig",
        "workers": "eSurgeWorkerConfig",
        "parsing": "eSurgeParsingConfig",
        "vision": "eSurgeVisionConfig",
        "distributed": "eSurgeDistributedConfig",
        "drafter": "eSurgeDrafterConfig",
    }
    esurge_subsections: dict[str, Any] = {}
    if "esurge_config" in extra_modules:
        ec_mod = extra_modules["esurge_config"]
        for sub_key, cls_name in esurge_subsection_map.items():
            sub_cls = _find_class(ec_mod, cls_name)
            esurge_subsections[sub_key] = {
                "class": cls_name,
                "summary": _summary(ast.get_docstring(sub_cls)) or "",
                "fields": _extract_typed_dict_fields(sub_cls, ec_mod, aliases),
            }

    actions, serve_section = _extract_elarge_actions(package_root / "scripts" / "elarge.py")
    elarge_only_keys, elarge_env_keys = _extract_elarge_only_keys(types_dir / "training.py")
    environments = _extract_environments(package_root / "environments", package_root)
    tool_parsers = _extract_registered_parsers(package_root / "inference" / "tools" / "parsers", package_root)
    reasoning_parsers = _extract_registered_parsers(package_root / "inference" / "reasoning" / "parsers", package_root)
    benchmarks, benchmarks_by_category = _extract_benchmarks(
        package_root / "inference" / "evaluations" / "benchmark_registry.py"
    )

    auxiliary_roles = {
        "reference_model": {
            "loader_key": "reference_loader",
            "sharding_key": "reference_sharding",
            "base_config_key": "reference_base_config",
            "description": "Frozen reference policy for DPO, KTO, BCO, GRPO, PPO, and online preference trainers.",
        },
        "reward_model": {
            "loader_key": "reward_loader",
            "sharding_key": "reward_sharding",
            "base_config_key": "reward_base_config",
            "description": (
                "Scalar reward model for GRPO/GSPO/PPO/Online DPO/SDPO trainers "
                "(alternative to reward_funcs or environments)."
            ),
        },
        "target_model": {
            "loader_key": "target_loader",
            "sharding_key": "target_sharding",
            "base_config_key": "target_base_config",
            "description": "Frozen target/verifier model for speculative-decoding drafter training.",
        },
        "teacher_model": {
            "loader_key": "teacher_loader",
            "sharding_key": "teacher_sharding",
            "base_config_key": "teacher_base_config",
            "description": "Teacher model for knowledge distillation, GKD, on-policy distillation, and GOLD.",
        },
    }

    sections = {
        "base_config": {
            "class": "BaseCfg",
            "summary": _summary(ast.get_docstring(base_cfg_cls)) or "",
            "fields": _extract_typed_dict_fields(base_cfg_cls, type_modules["engine"], aliases),
            "values_fields": base_config_values_fields,
            "operation_configs_fields": _extract_typed_dict_fields(op_configs_cls, type_modules["model"], aliases),
        },
        "esurge": {
            "class": "eSurgeCfg",
            "summary": _summary(ast.get_docstring(esurge_cfg_cls)) or "",
            "fields": _extract_typed_dict_fields(esurge_cfg_cls, type_modules["engine"], aliases),
            "subsections": esurge_subsections,
        },
        "eval": {
            "class": "EvalKwargs",
            "summary": _summary(ast.get_docstring(eval_cls)) or "",
            "fields": eval_fields,
            "benchmark_fields": bench_fields,
        },
        "loader": {
            "class": "LoaderCfg",
            "summary": _summary(ast.get_docstring(loader_cls)) or "",
            "fields": _extract_typed_dict_fields(loader_cls, type_modules["model"], aliases),
        },
        "mixture": {
            "class": "DataMixtureCfg",
            "summary": _summary(ast.get_docstring(data_mixture_cls)) or "",
            "fields": mixture_fields,
            "inform_text_fields": _extract_typed_dict_fields(text_inform_cls, type_modules["data"], aliases),
            "inform_visual_fields": _extract_typed_dict_fields(visual_inform_cls, type_modules["data"], aliases),
            "tokenization_fields": _extract_typed_dict_fields(tokenization_cls, type_modules["data"], aliases),
            "save_fields": _extract_typed_dict_fields(save_cls, type_modules["data"], aliases),
        },
        "model": {
            "class": "ModelCfg",
            "summary": _summary(ast.get_docstring(model_cls)) or "",
            "fields": _extract_typed_dict_fields(model_cls, type_modules["model"], aliases),
        },
        "platform": {
            "class": "PlatformCfg",
            "summary": _summary(ast.get_docstring(platform_cls)) or "",
            "fields": _extract_typed_dict_fields(platform_cls, type_modules["infra"], aliases),
        },
        "quantization": {
            "class": "QuantizationCfg",
            "summary": _summary(ast.get_docstring(quant_cls)) or "",
            "fields": quant_fields,
            "model_quantization_fields": _extract_typed_dict_fields(
                quant_model_cls, type_modules["quantization"], aliases
            ),
        },
        "serve": serve_section,
        "sharding": {
            "class": "ShardingCfg",
            "summary": _summary(ast.get_docstring(sharding_cls)) or "",
            "fields": _extract_typed_dict_fields(sharding_cls, type_modules["infra"], aliases),
        },
    }

    return {
        "actions": actions,
        "auxiliary_roles": auxiliary_roles,
        "benchmarks": benchmarks,
        "benchmarks_by_category": benchmarks_by_category,
        "easydel_revision": _schema_revision(package_root),
        "elarge_environment_trainer_keys": elarge_env_keys,
        "elarge_only_trainer_keys": elarge_only_keys,
        "enums": enums,
        "environments": environments,
        "generated_by": GENERATED_BY,
        "reasoning_parsers": reasoning_parsers,
        "root_keys": root_fields,
        "sections": sections,
        "tool_parsers": tool_parsers,
    }


def render(catalog: dict[str, Any]) -> str:
    return json.dumps(catalog, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def resolved_field_names(catalog: dict[str, Any], trainer_id: str) -> set[str]:
    mro = catalog["trainers"][trainer_id]["mro"]
    return {field_name for cls in mro for field_name in catalog["classes"][cls]["fields"]}


def _check_field_specs(where: str, names: set[str], spec: dict[str, Any], problems: list[str]) -> None:
    for field_name, why in spec.get("fields", {}).items():
        if field_name not in names:
            problems.append(f"essentials: {where}.{field_name} is not a field of the catalog")
        if not isinstance(why, str) or not why.strip():
            problems.append(f"essentials: {where}.{field_name} needs a one-line explanation")
    for group in spec.get("one_of", []):
        group_fields = group.get("fields") if isinstance(group, dict) else None
        if not isinstance(group_fields, list) or len(group_fields) < 2:
            problems.append(f"essentials: {where}.one_of entries need at least two fields")
            continue
        for field_name in group_fields:
            if field_name not in names:
                problems.append(f"essentials: {where}.one_of {field_name} is not a field of the catalog")
        if not isinstance(group.get("why"), str) or not group["why"].strip():
            problems.append(f"essentials: {where}.one_of {group_fields} needs a one-line explanation")


def validate_essentials(
    catalog: dict[str, Any],
    essentials: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> list[str]:
    """Return problems with the curated essentials (unknown trainers, fields, launch inputs, or mode presets)."""

    problems: list[str] = []
    common = essentials.get("common", {})
    _check_field_specs("common", set(catalog["classes"][BASE_CLASS]["fields"]), common, problems)
    for key, why in common.get("launch", {}).items():
        if key not in COMMON_LAUNCH_INPUTS:
            problems.append(f"essentials: common launch input {key!r} is not one of {sorted(COMMON_LAUNCH_INPUTS)}")
        if not isinstance(why, str) or not why.strip():
            problems.append(f"essentials: common launch input {key!r} needs a one-line explanation")
    for trainer_id, spec in sorted(essentials.get("trainers", {}).items()):
        if trainer_id not in catalog["trainers"]:
            problems.append(f"essentials: unknown trainer {trainer_id!r}")
            continue
        _check_field_specs(trainer_id, resolved_field_names(catalog, trainer_id), spec, problems)
        for launch_input, detail in spec.get("launch_inputs", {}).items():
            if launch_input not in LAUNCH_INPUTS:
                problems.append(f"essentials: {trainer_id} launch input {launch_input!r} is not an auxiliary model")
            if not isinstance(detail, dict) or not isinstance(detail.get("why"), str):
                problems.append(f"essentials: {trainer_id}.{launch_input} needs {{'required': bool, 'why': str}}")
            elif not isinstance(detail.get("required"), bool):
                problems.append(f"essentials: {trainer_id}.{launch_input}.required must be a boolean")

    known_actions: set[str] = set()
    known_root_keys: set[str] = set()
    if schema is not None:
        for act_name, act_spec in schema.get("actions", {}).items():
            known_actions.add(act_name)
            known_actions.update(act_spec.get("aliases", ()))
        known_root_keys = set(schema.get("root_keys", {})) | {"actions", "config", "elarge_model", "elm"}

    for mode_id, mode_spec in sorted(essentials.get("modes", {}).items()):
        if not isinstance(mode_spec, dict):
            problems.append(f"essentials: mode {mode_id!r} must be an object")
            continue
        for req_key in ("label", "description"):
            if not isinstance(mode_spec.get(req_key), str) or not mode_spec[req_key].strip():
                problems.append(f"essentials: mode {mode_id!r} needs non-empty {req_key}")
        for trainer_id in mode_spec.get("trainers", []):
            if trainer_id not in catalog["trainers"]:
                problems.append(f"essentials: mode {mode_id!r} references unknown trainer {trainer_id!r}")
        default_trainer = mode_spec.get("default_trainer")
        if default_trainer is not None and default_trainer not in catalog["trainers"]:
            problems.append(f"essentials: mode {mode_id!r} default_trainer {default_trainer!r} is unknown")
        if known_actions:
            for action_item in mode_spec.get("default_actions", []):
                action_name = action_item if isinstance(action_item, str) else next(iter(action_item), "")
                if action_name not in known_actions:
                    problems.append(f"essentials: mode {mode_id!r} references unknown action {action_name!r}")
        template = mode_spec.get("template")
        if template is not None:
            if not isinstance(template, dict):
                problems.append(f"essentials: mode {mode_id!r} template must be an object")
            elif known_root_keys:
                cfg_block = template.get("config") if isinstance(template.get("config"), dict) else template
                for k in cfg_block:
                    if k not in known_root_keys:
                        problems.append(f"essentials: mode {mode_id!r} template has unknown root key {k!r}")
    return problems


def _load_essentials(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CatalogError(f"{path} must hold a JSON object")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="EasyDeL easydel/trainers directory")
    parser.add_argument("--output", type=Path, default=CATALOG_PATH, help="trainer catalog JSON path")
    parser.add_argument("--schema-output", type=Path, default=SCHEMA_PATH, help="eLarge schema JSON path")
    parser.add_argument("--essentials", type=Path, default=ESSENTIALS_PATH, help="curated essentials JSON path")
    parser.add_argument("--check", action="store_true", help="fail when any committed catalog is stale")
    args = parser.parse_args(argv)

    if not args.source.is_dir():
        if args.check:
            print(f"skip: EasyDeL trainer sources not found at {args.source}; catalog not checked")
            return 0
        print(f"error: EasyDeL trainer sources not found at {args.source}", file=sys.stderr)
        return 2

    try:
        catalog = build_catalog(args.source)
        schema = build_elarge_schema(args.source.resolve().parent)
        essentials = _load_essentials(args.essentials)
    except CatalogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if essentials is None:
        if args.check:
            print(f"error: {args.essentials} is missing", file=sys.stderr)
            return 1
        print(f"warning: {args.essentials} is missing; essentials not validated", file=sys.stderr)
    else:
        problems = validate_essentials(catalog, essentials, schema=schema)
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 1

    catalog_text = render(catalog)
    schema_text = render(schema)
    if args.check:
        stale: list[str] = []
        current_catalog = args.output.read_text(encoding="utf-8") if args.output.is_file() else ""
        if current_catalog != catalog_text:
            stale.append(f"{args.output} (EasyDeL {catalog['easydel_revision']})")
        current_schema = args.schema_output.read_text(encoding="utf-8") if args.schema_output.is_file() else ""
        if current_schema != schema_text:
            stale.append(f"{args.schema_output} (EasyDeL {schema['easydel_revision']})")
        if stale:
            print(
                f"{', '.join(stale)} is stale; run: uv run python {GENERATED_BY}",
                file=sys.stderr,
            )
            return 1
        print(
            f"ok: {len(catalog['trainers'])} trainers, {len(schema['sections'])} eLarge sections, "
            f"{len(schema['benchmarks'])} benchmarks, "
            f"{len(schema['environments']['registered'])} environments, "
            f"{len(schema['tool_parsers'])} tool parsers, "
            f"{len(schema['reasoning_parsers'])} reasoning parsers match EasyDeL {catalog['easydel_revision']}"
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(catalog_text, encoding="utf-8")
    args.schema_output.parent.mkdir(parents=True, exist_ok=True)
    args.schema_output.write_text(schema_text, encoding="utf-8")
    print(
        f"wrote {args.output} ({len(catalog_text.encode('utf-8'))} bytes): {len(catalog['trainers'])} trainers, "
        f"{len(catalog['classes'])} config classes, EasyDeL {catalog['easydel_revision']}"
    )
    print(
        f"wrote {args.schema_output} ({len(schema_text.encode('utf-8'))} bytes): "
        f"{len(schema['sections'])} eLarge sections, {len(schema['actions'])} actions, "
        f"{len(schema['benchmarks'])} benchmarks, "
        f"{len(schema['environments']['registered'])} environments, "
        f"{len(schema['environments']['harnesses'])} harnesses, "
        f"{len(schema['tool_parsers'])} tool parsers, "
        f"{len(schema['reasoning_parsers'])} reasoning parsers, EasyDeL {schema['easydel_revision']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
