# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dependency-light helpers shared by tool/reasoning parsers and serving utilities."""

from __future__ import annotations

import importlib.util
import os
import sys
import typing as tp
from types import ModuleType


def import_from_path(module_name: str, file_path: str | os.PathLike) -> ModuleType:
    """Load a plugin file, registering it before executing its module body.

    Args:
        module_name: Name under which the plugin is registered in ``sys.modules``.
        file_path: Absolute or relative path to the Python plugin file.

    Returns:
        The executed module object, also available in ``sys.modules``.

    Raises:
        ModuleNotFoundError: If importlib cannot create a spec for the path.
        FileNotFoundError: If the source file does not exist.
        AssertionError: If the module spec has no loader.
        Exception: Exceptions from plugin execution propagate unchanged.

    Notes:
        Matches the existing parser loaders: registration precedes execution,
        enabling self-imports and decorators, and remains in place if execution
        raises. A pre-existing module with the same name is replaced.
    """
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ModuleNotFoundError(f"No module named '{module_name}'")
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def is_list_of(
    value: object,
    typ: tp.Any,
    *,
    check: tp.Literal["first", "all"] = "first",
    raise_on_invalid_check: bool = True,
) -> bool:
    """Check list elements with the parser and serving compatibility policies.

    Args:
        value: Value to inspect; non-lists always return ``False``.
        typ: Type or tuple of types accepted by ``isinstance``.
        check: ``"first"`` checks only the first element; ``"all"`` checks all
            elements. Both modes accept empty lists.
        raise_on_invalid_check: Raise for an unknown mode (the parser-helper
            behavior). Set to ``False`` to return ``False`` instead, as the
            eSurge compatibility wrapper does.

    Returns:
        Whether the requested list elements match ``typ``. The first-element
        heuristic does not guarantee that every element has the expected type.

    Raises:
        AssertionError: If a list is passed with an unknown mode and
            ``raise_on_invalid_check`` is true.
        TypeError: If an inspected element is checked against an invalid type.
    """
    if not isinstance(value, list):
        return False
    if check == "first":
        return len(value) == 0 or isinstance(value[0], typ)
    if check == "all":
        return all(isinstance(v, typ) for v in value)
    if raise_on_invalid_check:
        tp.assert_never(check)
    return False


def model_type_matches(mt: str, prefix: str) -> bool:
    """Match ``prefix`` against ``mt`` at string-start or separator token boundaries.

    Args:
        mt: Lowercased model type string from configuration.
        prefix: Candidate model-family prefix key to test.

    Returns:
        ``True`` when ``prefix`` matches ``mt`` at a boundary without splitting
        an alphabetic identifier token.
    """
    if mt == prefix:
        return True
    if mt.startswith(prefix):
        nxt = mt[len(prefix)]
        if prefix[-1].isdigit() or nxt in "_-./" or nxt.isdigit():
            return True
    idx = mt.find(prefix)
    while idx != -1:
        before_ok = idx == 0 or mt[idx - 1] in "_-./"
        end = idx + len(prefix)
        after_ok = end == len(mt) or mt[end] in "_-./" or mt[end].isdigit() or prefix[-1].isdigit()
        if before_ok and after_ok:
            return True
        idx = mt.find(prefix, idx + 1)
    return False


class BaseParserManager:
    """Shared class-level registry logic for tool and reasoning parser managers.

    Subclasses set ``_registry_attr`` (name of the class-level ``dict[str, type]``),
    ``_base_parser_cls`` (required base class for registered parsers), and optionally
    ``_name_list_check`` (``"first"`` or ``"all"`` for ``is_list_of`` validation).
    """

    _registry_attr: tp.ClassVar[str]
    _base_parser_cls: tp.ClassVar[type]
    _name_list_check: tp.ClassVar[tp.Literal["first", "all"]] = "all"

    @classmethod
    def _registry(cls) -> dict[str, type]:
        """Return the concrete subclass's parser registry dictionary."""
        return getattr(cls, cls._registry_attr)

    @classmethod
    def _register_module(
        cls,
        module: type,
        module_name: str | list[str] | None = None,
        force: bool = True,
    ) -> None:
        """Validate ``module`` and register it under one or more names."""
        base_cls = cls._base_parser_cls
        if not issubclass(module, base_cls):
            raise TypeError(f"module must be subclass of {base_cls.__name__}, but got {type(module)}")
        if module_name is None:
            module_name = module.__name__
        if isinstance(module_name, str):
            module_name = [module_name]
        registry = cls._registry()
        for name in module_name:
            if not force and name in registry:
                existed_module = registry[name]
                raise KeyError(f"{name} is already registered at {existed_module.__module__}")
            registry[name] = module

    @classmethod
    def register_module(
        cls,
        name: str | list[str] | None = None,
        force: bool = True,
        module: type | None = None,
    ) -> type | tp.Callable:
        """Register a parser class directly or as a class decorator."""
        if not isinstance(force, bool):
            raise TypeError(f"force must be a boolean, but got {type(force)}")

        if not (name is None or isinstance(name, str) or is_list_of(name, str, check=cls._name_list_check)):
            raise TypeError(f"name must be None, an instance of str, or a sequence of str, but got {type(name)}")

        if module is not None:
            cls._register_module(module=module, module_name=name, force=force)
            return module

        def _register(target: type) -> type:
            """Register ``target`` and return it so the decorator preserves the class."""
            cls._register_module(module=target, module_name=name, force=force)
            return target

        return _register
